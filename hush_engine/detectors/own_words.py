"""Names, addresses, birth dates and numbers in Spanish, Portuguese, French, Italian, German and Dutch documents.

The words of each language (titles, street words, labels, months, ordinary words) are in
data/languages/*.json, written from general knowledge. The language is found by its small words,
so an English document is left as it is. Everything here works on the text alone, without a network.
"""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, Iterator, List, NamedTuple, Optional, Pattern, Tuple

import hush_engine.data

from .addresses import _everyday
from .national_numbers import access_cards
from .short_texts import short_language
from .structured import Match

_UP = "A-ZÀ-ÖØ-ÞĀĂĄĆČĎĐĒĘĚĞĢĪİĶŁĽĻŃŇŅŌŐŒŘŚŠŞȘŤȚŪŮŰŲŴŶŹŽŻ"
_CAP = rf"[{_UP}][^\W\d_]*(?:['’\-][^\W\d_]+)*"
_INITIALS = r"(?:[A-Z]\.[ ]?){1,4}"
_TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


class Language(NamedTuple):
    code: str
    small: FrozenSet[str]
    ordinary: FrozenSet[str]
    endings: Pattern
    title: Pattern
    titled: Pattern
    particle: Pattern
    born: Pattern
    answer: Pattern
    nickname: Pattern
    family: Pattern
    street: List[Pattern]
    staff: Pattern
    case: Pattern
    national: Pattern
    extension: Pattern
    things: Pattern
    call: Pattern
    more: List[Tuple[str, str, Pattern]]
    sample: str  # Small words that make a text this language, for tests


def _signs(words: str) -> str:
    """The text was normalized: "n.º" has become "n.o"."""
    return re.sub(r"(?<![\[°])º(?![\]°])", "[ºo°]", words.replace("[°º]", "[ºo°]").replace("[ºo°]", "\0")).replace("\0", "[ºo°]").replace("ª", "[ªa]")


# --- Numbers after a label --------------------------------------------------------------------

_MARKS = r"(?:[ ]?(?:\*\*|[:=|>]|-(?=[ ])){1,4}[ ]?)"
_BETWEEN = r"[\"'”]?(?:[ ]\([^()\n]{1,25}\))?(?:" + _MARKS + r")?[ ]{0,3}(?:n\.?[ºo°][ ]?|nr\.?[ ]?|número[ ]|numero[ ]|no\.[ ]?)?[:=#]?[ ]{0,3}[\"'“]?(?:n\.?[ºo°][ ]?|nr\.?[ ])?"
_NATIONAL_VALUE = (r"(?P<value>(?=(?:[^\d\n]{0,8}\d){5})(?:(?:RG|CC|CE|TI|V|E|CI)[ .\-]{1,2})?[A-Z&Ñ]{0,4}[\-.]?\d[\dA-Z]*(?:[.\-/][\dA-Z]+|[ ]\d[\dA-Z]*|[ ][A-Z]{1,3}\d[\dA-Z]*)*(?:[ ]SSP/[A-Z]{2})?)(?!\w)")
_STAFF_VALUE = r"(?P<value>(?=[A-Z\-./]{0,10}\d)[A-Z]{0,6}(?:[\-./][A-Z]{1,6}){0,2}[\-./]?\d[\dA-Z]*(?:[.\-][\dA-Z]+){0,3})(?![\w%]|[ ](?:€|euros?|%))"
_CASE_VALUE = r"(?P<value>(?=[^\s\"']{0,20}\d)[A-Z0-9](?:[\w.\-]|/(?=\w)){3,30}(?:[ ]/[ ][A-Z]{2}[ ][A-Z]{1,3}[ ][\d\-]{3,9})?)(?!\w)"
_ANY_NUMBER = re.compile(
    r"(?<![^\W_])(?i:[a-zäöüß]{3,}(?:nummer|nr\.?|kennung|zeichen|kenmerk)|(?:número|numero|num\.?|n\.?[ºo°]|código|codigo|code|codice|numéro|n[°º]|referencia|referência|référence|riferimento|ref\.?|réf\.?|folio|ticket|protocolo|pedido|commande|bestelling|dossier)"
    r"(?:[ _](?:de|do|da|del|della|du|di|d['’]|la|el|van)?[ _]?[a-zà-ž]{3,15}){0,3})[\"']?(?:" + _MARKS + r"|[ ]?[:=#]{1,2}[ ]?)[\"']?(?P<value>(?=(?:[^\s\d]{0,8}\d){4})[A-Z0-9][A-Z0-9./\-]{3,30}(?<![./\-]))(?![\w])")
_ACCOUNT = re.compile(r"(?<![^\W_])(?i:conta(?: corrente| poupança)?|cuenta(?: corriente| de ahorros)?|compte(?: courant)?|konto(?:nummer|nr\.?)?|rekening(?:nummer)?|conto(?: corrente)?)(?: n\.?[ºo°]| n[°º])?[ ]?[:#][ ]?(?P<value>\d[\d.\- ]{3,24}\d(?:-[\dXx])?)(?![\w])")
_USER = re.compile(r"(?<![^\W_])(?i:usuari[oa]|utilizador[a]?|usuári[oa]|utilisateur|utente|benutzer(?:name|in)?|nutzer|gebruiker(?:snaam)?|operador[a]?|operator|operatore|opérateur)[\"']?(?:[ ]?[:=][ ]?[\"']?|[ ])(?P<value>(?=[A-Z]*(?:[A-Z]{4}|[a-z]*[\d_.]))[A-Za-z][\w.\-]{3,30}(?<![.\-]))(?![\w@])")
# "o chamado 482913 foi fechado": a noun for something with a number, and a number that is no amount, year or date
_THING_NUMBER = (r"(?:[ ](?:n\.?[ºo°r]\.?|n[°º]|num\.?|nummer|número|numero|numéro|nr\.?|de|é|es|è|ist|is|est|#))?[ ]?[:#]?[ ]?(?P<value>(?=(?:[^\s\d]{0,6}\d){LEAST})[A-Z0-9][A-Z0-9./\-]{3,30}(?<![./\-]))"
                 r"(?![\w%€$£]|[.,/\-]\w|[ ]?(?:%|€|\$|£|R\$|EUR|USD|BRL|CHF|(?:euro|reai|real|peso|dól|dol|franc|mil|unid|unit|stuk|stück|pessoa|persona|person|client|hora|heure|ore|stunden|uur|dia|día|jour|giorn|tag|dag|km|kg|metr|mètr|pont|point|punt)))")
# After a label or inside a sentence: "placa: RKT4B17", "inscrita na OAB sob nº 61.382/CE"
_THEN = (r"[\"'”]?(?:" + _MARKS + r"|[ ]?[#][ ]?|[ ](?:(?:sob |de |con |com |avec |con il |mit der |met )?(?:o |el |il |le |la |het )?(?:n\.?[ºo°r]\.?|n[°º]|num\.?|nummer|número|numero|numéro|nr\.?)|é|es|è|ist|is|est)[ ]|[ ])[\"'“]?[ ]?"
         r"(?:(?:n\.?[ºo°r]\.?|n[°º]|nr\.?)[ ]?)?")
_MORE = (("plate", "VEHICLE", "labelled_plate", r"(?=[A-Z\d \-]{0,8}\d)(?=[\d \-]{0,8}[A-Z])[A-Z\d]{1,4}(?:[ \-]?[A-Z\d]{1,4}){1,2}|(?=[A-Z]*\d)[A-HJ-NPR-Z\d]{17}|\d{9,11}"),
         ("licence", "ID", "labelled_licence", r"/?(?:[A-Z]{2}[ \-]?)?\d{1,3}\.\d{3}(?:[ ]?[/\-][ ]?[A-Z]{2})?|/?(?:[A-Z]{2}[ \-]?)?\d{4,11}(?:[ ]?[/\-][ ]?[A-Z]{1,2})?"),
         ("health", "ID", "labelled_health_number", r"[A-Z]{0,4}[ \-]?\d[\dA-Z .\-]{3,24}\d"),
         ("account", "BANK_NUMBER", "labelled_account", r"\d[\d.]{2,14}-[\dXx]|(?<=[\"':=| ])\d{6,20}"))
_AMOUNT = re.compile(r"\d{1,3}(?:[.]\d{3})+|\d{1,4}([./\-])\d{1,2}\1\d{1,4}")
_A_PHONE = r"(?P<value>(?:\+|00)?\(?\d[\d ()./\-]{6,18}\d)(?![\w]|[.,/\-]\d)"
_DAY_OR_YEAR = re.compile(r"(?:19|20)\d\d|\d{1,4}([./\- ])\d{1,2}\1\d{1,4}")
_LOGIN = re.compile(r"(?<![^\W_])(?i:login|usuari[oa]|utilizador[a]?|usuári[oa]|nome de usuário|nombre de usuario|utilisateur|nom d['’]utilisateur|utente|nome utente|benutzer(?:name)?|gebruiker(?:snaam)?|identifiant|inlognaam|anmeldename|username)"
                    r"[\"']?[ ]?(?:\*\*|[:=|>]){1,3}[ ]?[\"'“]?(?P<value>[a-z][a-z0-9_.\-]{3,30}(?<![.\-]))(?![\w@ ]|[.\-]\w)")
# German and Italian courts: "138 Js 6138/23", "1138/2023 RGNR"
_COURT_FILE = re.compile(r"(?<![\w./\-])(?:\d{1,4}[ ][A-Z][A-Za-z]{0,3}[ ]\d{1,6}/\d\d(?:\d\d)?|\d{1,6}/(?:19|20)\d\d[ ](?:RGNR|R\.G\.N\.R\.|R\.?G\.?)|C/\d\d/\d{5,7}(?:[ ]/[ ]\w{2}[ ]\w{2}[ ][\d\-]{4,8})?)(?![\w/])")

# --- Addresses --------------------------------------------------------------------------------

_HOUSE = r"(?:[nN]\.?[ºo°][ ]?|nr\.?[ ]?|núm\.?[ ]?|num\.?[ ]?|número[ ]|No\.?[ ]?|#[ ]?|Lote[ ]|lote[ ]|km\.?[ ]?|KM[ ]?)?(?:\d{1,2}\.\d{3}|\d{1,5}|[Ss]/[Nn])(?!\d)(?:[ ]?[A-Za-z](?![\w]))?(?:[ ]?[\-/–][ ]?\d{1,4}[A-Za-z]?)?(?:[ ](?:bis|ter|sur|norte|este|oeste)\b)?(?![\w%€]|[.,]\d|\.?[ºo°ª])"
_SMALL = r"(?:de|del|da|do|das|dos|di|du|des|della|dei|delle|dell['’]|d['’]|la|las|los|le|les|lo|el|e|y|of|van|von|der|den|dem|het|ter|ten|sur|sous|aux?|à|a|l['’]|san|santa|in|en)"
_STREET_NAME = rf"(?:(?:\d{{1,3}}[A-Za-z]?(?:[ ]bis)?[ªa]?|{_SMALL}|{_CAP}\.?|[{_UP}]\.)[ ]?(?:(?<=[ '’])|(?=[,\n]))){{1,7}}"
_TAIL_GAP = re.compile(r"[ ]?[,;][ ]*\n?[ ]*|[ ][\-–—·][ ]|[ ]?\n[ ]*|[ ]\(|[ ]")
_FLOOR = (r"(?:(?:piso|planta|puerta|pta\.?|escalera|esc\.?|portal|bloque|blq\.?|edificio|edif\.?|departamento|depto\.?|dpto\.?|dto\.?|interior|int\.?|local|nave|of\.?|oficina|torre|casa|manzana|mz\.?|lote|etapa|sector|urb\.?|barrio|mirador|"
          r"apto\.?|apt\.?|apartamento|ap\.?|andar|sala|bloco|bl\.?|cobertura|cob\.?|conjunto|conj\.?|cj\.?|etapa|sector|urb\.?|barrio|mirador|quadra|qd\.?|lt\.?|fração|fracção|loja|cave|r/c|rés-do-chão|"
          r"app\.?|appt\.?|appartement|bureau|étage|bât\.?|bâtiment|porte|suite|résidence|escalier|unité|"
          r"scala|piano|palazzina|appartamento|"
          r"wohnung|whg\.?|stock|og|etage|hinterhaus|vorderhaus|aufgang|bus|huis|verdieping|kamer|hs)(?:[ ]?(?:n\.?[ºo°][ ]?)?(?:\d{1,4}(?:[ºo°ª])?[A-Za-z]?|(?<=[ .])(?-i:[A-Z]{1,2})\b))?|"
          r"\d{1,2}[ ]?[.]?[ ]?(?-i:[ºo°ªa])(?:[ ]?(?:[A-Za-z]\b|izq\w*\.?|dcha\.?|derecha|izquierda|esq\.?|dto\.?|dt\.?|fte\.?|frente|andar|piso|planta))?|\d{1,2}(?:er|e|ème|ère)[ ]étage|\d{1,2}\.?[ ](?:OG|og|Stock|Etage|étage|verdieping|piano))(?!\w)")
_TAIL_CODE = (r"(?:(?:CEP|C\.?P\.?|cp)[ :]{0,2})?(?:\d{5}-\d{3}|\d{4}-\d{3}|\d{8}(?=[ ][A-Z])|(?:D-|F-|I-|E-|CH-|A-|B-|L-|NL-)?\d{4,5}|\d{6}(?=[ ,])|\d{4}[ ]?[A-Z]{2}|[A-Z]\d{4}[A-Z]{3}|[A-Z]\d[A-Z][ ]?\d[A-Z]\d)(?![\w]|[.,]\d)")
_TAIL_NAME = rf"(?:{_CAP}\.?|[A-Z]\.)(?:[ \-](?:{_SMALL}[ ]){{0,2}}{_CAP}){{0,4}}(?:[ ]\((?:{_CAP}|[A-Z]{{2}})\))?(?:[ ]?/[ ]?[A-Z]{{2}}\b|,[ ][A-Z]{{2,4}}(?=[ ,]))?(?![\w])"
_TAIL = [("floor", re.compile(_FLOOR, re.IGNORECASE)), ("code", re.compile(_TAIL_CODE)), ("name", re.compile(_TAIL_NAME)),
         ("between", re.compile(rf"entre[ ]{_STREET_NAME}", re.IGNORECASE)), ("house", re.compile(r"(?:\d{1,2}\.\d{3}|\d{1,4})[A-Za-z]?(?![\w%€]|[.,]\d)"))]


@lru_cache(maxsize=1)
def _languages() -> Dict[str, Language]:
    out = {}
    for path in sorted(Path(hush_engine.data.__file__).with_name("languages").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        months = "|".join(sorted(map(re.escape, d["months"].split()), key=len, reverse=True))
        date = (rf"(?P<value>(?:\d{{1,2}}|1er|1[ºo°])\.?[ ](?:de[ ])?(?:{months})\.?(?:,?[ ](?:de[l]?[ ])?\d{{4}})?|\d{{1,2}}[./\- ]\d{{1,2}}[./\- ](?:\d{{4}}|\d\d)|\d{{4}}-\d\d-\d\d|(?:{months})[ ](?:de[ ])?\d{{4}}|"
                rf"\d{{1,2}}[\-/](?:{months})[\-/]\d{{2,4}}|\d{{1,2}}[\-/. ](?:\d{{1,2}}|{months})[\-/. ]['’]\d\d|\d{{1,2}}[ ](?:dias[ ])?(?:de[ ])?(?:{months})[ ]de[l]?[ ](?:\d{{4}}|\d\d)|"
                rf"[a-zß]{{3,24}}(?:[ ](?:de[ ])?|\.[ ])(?:{months})[ ](?:de[l]?[ ])?\d{{4}}|(?:19[2-9]\d|200\d))(?!\w|[./\-]\d)")
        title = _signs(d["titles"])
        particle = d["particles"]
        name = rf"(?:{_INITIALS}[ ]?)?{_CAP}(?:(?:[ ]|(?<=\.))(?:(?:{particle})[ ]|d['’])?(?:{_CAP}|[A-Z]\.(?=[ ]))){{0,5}}"
        streets = []
        code = r"(?=,[ ]?\n?[ ]?(?:\d{4}-\d{3}|(?:[A-Z]{1,2}-)?\d{4,5})[ ])"  # "avenue Salmon, 52819 Vaux"
        # Any name with a house number, after words that announce an address
        streets.append(re.compile(rf"(?<![^\W_])(?:{d['lives']})[\"']?[ ]{{0,3}}(?:[:=][ ]*\n?[ ]*[\"']?|[ ])[ ]{{0,3}}(?P<value>(?-i:(?:\d{{1,5}}[A-Za-z]?,?[ ])?[{_UP}])(?-i:{_STREET_NAME})?(?:[ ]?,)?[ ]?(?-i:{_HOUSE}))", re.IGNORECASE))
        if "street_before" in d:
            kind = _signs(d["street_before"])
            streets += [re.compile(rf"(?<![\w.])(?:{kind})[ ]?(?-i:{_STREET_NAME})(?:[ ]?,)?[ ]?(?-i:{_HOUSE})", re.IGNORECASE),
                        re.compile(rf"(?<![\w.])(?:{kind})[ ](?-i:{_STREET_NAME}){code}", re.IGNORECASE),
                        re.compile(rf"(?<![\w.,/\-])\d{{1,5}}(?:[ ]?(?:bis|ter|[A-Da-d]\b))?,?[ ](?:{kind})[ ](?-i:{_STREET_NAME})", re.IGNORECASE)]
        if "street_end" in d:
            streets += [re.compile(rf"(?<![\w.])(?-i:{_CAP}\.?[ ]){{0,3}}(?-i:[{_UP}])?[^\W\d_\n]*?(?:[ \-])?(?:{d['street_end']})[ ](?-i:{_HOUSE})", re.IGNORECASE),
                        re.compile(rf"(?<![\w.])(?:Am|An de[rmn]|Auf de[rmn]|Im|In de[rmn]?|Zu[mr]|Unter den|Aan de[n]?|Op de[n]?|Alte[rs]?|Neue[rs]?)[ ]{_CAP}[ ]{_HOUSE}(?=,?[ ]?\n?[ ]?(?:D-)?\d{{4,5}}\b)")]
        label = lambda key: rf"(?<![^\W_])(?:{_signs(d[key])})(?![^\W_])"
        out[path.stem] = Language(
            path.stem, frozenset(d["common"].split()), frozenset(d["ordinary"].split()) | frozenset(d["common"].split()),
            re.compile(rf"[^\W\d_]{{3,}}(?:{'|'.join(d['endings'].split())})"),
            re.compile(rf"(?<![\w.])(?:{title})[ ]+$"), re.compile(rf"(?<![\w.])(?P<title>(?:{title})[ ]+)(?P<name>{name})"),
            re.compile(rf"[ ](?:(?:{particle})[ ]|d['’])?"),
            re.compile(label("born") + r"(?:[\"']?[ ]*(?:\([^()\n]{1,20}\))?[ ]*[:=|,]?[ ]*[\"'“]?)(?:(?:le|el|il|am|op|em|a|é|es|è|ist|is|de|dia|día|il giorno)[ ]){0,2}" + date, re.IGNORECASE),
            re.compile(rf"(?<![\w.,/\-])(?P<value>\d{{1,2}}\.?[ ](?:de[ ])?(?:{months})\.?[ ](?:de[l]?[ ])?(?:19\d\d|20[01]\d))(?!\w)", re.IGNORECASE),
            re.compile(label("nickname") + rf"[\"']?[ ]*[:=]?[ ]*[«\"'“(]?[ ]?(?P<value>(?-i:{_CAP}(?:[ ]{_CAP})?))", re.IGNORECASE),
            re.compile(rf"(?<![^\W_])(?:{d['family']}),?[ ](?P<value>{_CAP}(?:[ ](?:(?:{particle})[ ])?{_CAP}){{0,2}})"),
            streets,
            re.compile(label("staff") + _BETWEEN + f"(?-i:{_STAFF_VALUE})", re.IGNORECASE),
            re.compile(label("case") + _BETWEEN + f"(?-i:{_CASE_VALUE})", re.IGNORECASE),
            re.compile(label("national") + _BETWEEN + f"(?-i:{_NATIONAL_VALUE})", re.IGNORECASE),
            re.compile(rf"[ ]?[,/(]?[ ]?(?:{d['extension']})[ ]?[:#]?[ ]?\d{{2,6}}\)?(?!\d)", re.IGNORECASE),
            re.compile(rf"(?<![^\W_])(?:(?P<staff>(?i:{d['people_numbers']}))|(?i:{d['things']}))" + _THING_NUMBER.replace("LEAST", "4")),
            re.compile(rf"(?<![^\W_])(?:{d['call']})(?![^\W\d_])[^\d\n]{{0,25}}?" + _A_PHONE, re.IGNORECASE),
            [(kind, name, re.compile(rf"(?<![^\W_])(?i:{_signs(d[key])})" + _THEN + f"(?P<value>{value})(?![\\w]|[.,/\\-]\\d)")) for key, kind, name, value in _MORE],
            " ".join([w for w in d["common"].split() if w not in _ALSO_ENGLISH] * 40))
    return out


# Small words that English, addresses on the internet or abbreviations have too
_ALSO_ENGLISH = frozenset("do no com me on as at an in is it or so to he us we of plus son sans sur as door over under met uit van per tot men al se ha si ci mi ne par fait sent mais mit am auf est des les para bis ma sa ai vi lo la le".split())


@lru_cache(maxsize=8)
def language_of(text: str, short: bool = True) -> Optional[Language]:
    """The language with the most small words, if there are enough different ones. None for English.

    Without `short`, a text under 60 words counts only when its small words settle it."""
    from .name_evidence import _ordinary_words
    english = _ordinary_words()
    words = [w.lower() for w in _TOKEN.findall(text[:20000])]
    best, most = None, 0
    for language in _languages().values():
        hits = [w for w in words if (w in language.small and w not in _ALSO_ENGLISH) or (len(w) > 3 and w in language.ordinary and w not in english)]
        if len(hits) > most and len(set(hits)) >= 3 and len(hits) >= max(3, len(words) * (0.012 if len(set(hits)) >= 7 else 0.03)):
            best, most = language, len(hits)
        elif len(hits) > most and len(words) < 60 and len(set(hits)) >= 2:
            # A short text: two words of its own, and every third word is a small word of the language
            small = [w for w in words if w in language.small]
            if len(set(small)) >= 3 and len(small) * 3 >= len(words):
                best, most = language, len(hits)
    if short and best is None and len(words) < 60:
        best = _languages().get(short_language(text))
    return best


def _names_database():
    from .name_evidence import get_names_database
    return get_names_database()


def _plain_word(language: Language, word: str) -> bool:
    low = word.lower()
    if low in language.ordinary or re.sub(r"^[dlns]['’]", "", low) in language.ordinary:
        return True
    return len(low) > 5 and bool(language.endings.fullmatch(low)) and not _names_database().is_first_name(word.capitalize())


_ARTICLES = {"es": ("El", "La", "Los", "Las", "Un", "Una"), "pt": ("O", "A", "Os", "As", "Um", "Uma"), "fr": ("Le", "La", "Les", "Un", "Une"), "it": ("Il", "Lo", "La", "I", "Gli", "Le", "Un", "Una"),
             "de": ("Der", "Die", "Das", "Den", "Dem", "Ein", "Eine", "Einen", "Im", "Am"), "nl": ("De", "Het", "Een")}


def ordinary_here(entity, text: str) -> bool:
    """"Telefone de contato", "Staatsangehörigkeit": words of the document's language taken for a name or place."""
    if entity.entity_type not in ("PERSON", "LOCATION", "COMPANY") or re.search(r"\d", entity.text):
        return False
    if (entity.pattern_name or "").startswith("own_") and entity.pattern_name != "own_whole_name":
        return False
    language = language_of(text)
    if not language:
        return False
    words = [w for w in _TOKEN.findall(entity.text) if len(w) > 1 and not (len(w) < 4 and w.islower())]
    if not words:
        return False
    nouns = [w for w in words if w not in _ARTICLES[language.code]]
    if nouns and all(_plain_word(language, w) for w in nouns):
        # "Herr Winter" is a person, "Winter" a season
        at = re.search(r"[^\W\d_]+\W*$", entity.text)
        return not (entity.entity_type == "PERSON" and at and language.title.search(text[max(0, entity.start + at.start() - 24):entity.start + at.start()]))
    # "Le Conseil", "Das Gemüse", but "Le Pen" and "De Vries" are names
    names = _names_database()
    if entity.entity_type == "PERSON" and len(words) > 1 and words[0] in _ARTICLES[language.code] and not any(names.is_name(w) for w in words[1:]):
        return True
    # "Lugar de los hechos", "Centro de custo"
    if entity.entity_type == "LOCATION" and not entity.pattern_name and len(words) > 1:
        return _plain_word(language, words[0]) and all(w.islower() for w in words[1:])
    # Nouns have capitals in German: "Kontoinhaber", "Innere Medizin"
    return (language.code == "de" and entity.entity_type == "PERSON" and (entity.pattern_name or "") in ("", "speaker", "completed_name", "whole_name")
            and not any(names.is_name(w) for w in words))


def _people(text: str, language: Language, people: List[Tuple[int, int]]) -> Iterator[Match]:
    names = _names_database()

    def a_name(value: str) -> bool:
        return not all(_plain_word(language, w) for w in _TOKEN.findall(value) if len(w) > 1)

    spans = list(people)
    for m in language.titled.finditer(text):
        words = m["name"].split(" ")
        while len(words) > 1 and _plain_word(language, words[-1].strip(".")) and not names.is_name(words[-1]):
            words.pop()
        value = " ".join(words)
        first = re.match(_CAP, value)
        if len(m["title"].strip()) < 3 and "." not in m["title"] and len(words) < 2 and not names.is_name(value):
            continue
        if a_name(value) and not (first and len(words) == 1 and _plain_word(language, value)):
            spans.append((m.start(), m.start("name") + len(value)))
            yield Match(m.start(), m.start("name") + len(value), "PERSON", 0.9, "own_titled_name")
    spans = sorted(set(spans))
    ends = {}
    for a, b in spans:
        ends[a] = max(b, ends.get(a, 0))
    for a, b in spans:
        begin, end = a, b
        for _ in range(3):  # "Aina Roca i Puig", "Solange de Brie", "Inés Lago viuda de Prado"
            gap = language.particle.match(text, end)
            if gap and gap.end() in ends and ends[gap.end()] > gap.end():
                end = ends[gap.end()]
            else:
                break
        ahead = text[max(0, begin - 40):begin]
        # "Sjoukje van den" before "Berg": a first name in no list
        if (first := re.search(rf"(?<![\w.\-])(?P<first>{_CAP}){language.particle.pattern}$", ahead)) and first.end() - first.end("first") > 1 and not _plain_word(language, first["first"]):
            begin -= len(ahead) - first.start()
            ahead = text[max(0, begin - 24):begin]
        if initials := re.search(rf"(?<![\w.]){_INITIALS}$", ahead):
            begin -= len(ahead) - initials.start()
            ahead = text[max(0, begin - 24):begin]
        if title := language.title.search(ahead):
            begin -= len(ahead) - title.start()
        if (begin, end) != (a, b) and "\n" not in text[begin:end].strip():
            yield Match(begin, end, "PERSON", 0.9, "own_whole_name")
    for m in language.nickname.finditer(text):
        if a_name(m["value"]):
            yield Match(m.start("value"), m.end("value"), "PERSON", 0.9, "own_nickname")
    for m in language.family.finditer(text):  # "con su hijo Iker"
        if a_name(m["value"]) and not _plain_word(language, m["value"].split()[0]):
            yield Match(m.start("value"), m.end("value"), "PERSON", 0.85, "own_family")
    for m in _NAME_FIELD.finditer(text):
        value = m["value"]
        if a_name(value) and not (len(value) < 3):
            yield Match(m.start("value"), m.end("value"), "PERSON", 0.85, "own_name_field")
    for m in _LAST_FIRST.finditer(text):
        if names.is_first_name(m["first"]) and not _plain_word(language, m["last"]):
            yield Match(m.start(), m.end(), "PERSON", 0.85, "own_last_first")
    for m in _GLUED.finditer(text):
        if names.is_first_name(m["first"]) and (m["next"] in ("Van", "De", "Der", "Di", "Da") or not _plain_word(language, m["next"])) and not _plain_word(language, m["first"]) and (names.is_name(m["next"]) or re.search(r"\d", m.group())):
            yield Match(m.start(), m.end(), "PERSON", 0.85, "own_glued_name")
    for m in _WITH_PARTICLE.finditer(text):
        if names.is_first_name(m["first"]) and not _plain_word(language, m["first"]) and not _plain_word(language, m["last"]):
            yield Match(m.start(), m.end(), "PERSON", 0.85, "own_whole_name")
    for m in _AFTER_ROLE.finditer(text):
        words = m["value"].split("_")
        if any(names.is_name(w) for w in words) and not any(_plain_word(language, w) for w in words) and m["value"] != m["value"].upper():
            yield Match(m.start("value"), m.end("value"), "PERSON", 0.85, "own_name_after_role")


_NAME_FIELD = re.compile(
    rf"(?<![^\W_])(?i:nombres?(?: completo)?|apellidos?|nom(?:_| )complet|nom(?: de famille)?|prénoms?|prenoms?|nome(?: completo)?|sobrenome|cognome|naam|voornaam|achternaam|volledige naam|nachname|vorname|name|"
    rf"ansprechpartner(?:in)?|contactpersoon|titular|titulaire|intestatario|filiação \((?:mãe|pai)\))[\"']?[ ]?[:=][ ]?[\"'“]?(?P<value>{_CAP}(?:[ ](?:{_CAP}|[A-Z]\.|de|da|do|dos|das|di|del|della|von|van|der|den|du|la|i|y|e)(?![^\W_]))*(?<=\w))(?![^\W_]|[@.]\w|[ ]?:)")
_LAST_FIRST = re.compile(rf"(?<![\w,.])(?P<last>{_CAP}),(?P<first>{_CAP})(?![\w,])")
_WITH_PARTICLE = re.compile(rf"(?<![\w.])(?P<first>[{_UP}][a-zà-ž]{{2,}})[ ](?:de|di|van|von|van de[rn]?|von de[rm]|dos|das|de la)[ ](?P<last>{_CAP})(?!\w)")
_GLUED = re.compile(rf"(?<![^\W_])(?P<first>[{_UP}][a-zà-ž]{{2,}})(?P<next>[{_UP}][a-zà-ž]{{2,}})(?:[{_UP}][a-zà-ž]+|[{_UP}]{{1,2}}\d{{2,8}}|\d{{1,8}}){{0,6}}(?![^\W_])")
_AFTER_ROLE = re.compile(rf"(?<=[A-Za-z]_)(?P<value>{_CAP}(?:_{_CAP})?)(?![\w@])")


# "Vila Rosa, 32, Centro, 61382-177 Lagoinha / CE": the code and the state tell what it is
_BRAZIL_HEAD = re.compile(rf"(?<![\w.])(?:{_CAP}|[A-Z]\.)(?:[ ](?:(?:de|da|do|dos|das|e)[ ])?(?:{_CAP}|\d{{1,3}})){{0,6}}(?:(?:,|[ ]-)[ ][^\n,;:]{{1,40}}){{0,4}},?[ ]?$")
_BRAZIL = re.compile(rf"(?:-[ ])?(?:CEP:?[ ]?)?(?<!\d)\d{{5}}-?\d{{3}},?[ ](?:-[ ])?{_CAP}(?:[ ](?:(?:de|da|do|dos|das)[ ])?{_CAP}){{0,4}}[ ]?[/\-,][ ]?[A-Z]{{2}}(?!\w)")


def _addresses(text: str, language: Language) -> Iterator[Match]:
    for street in language.street:
        for m in street.finditer(text):
            first = m.start("value") if "value" in street.groupindex else m.start()
            words = _TOKEN.findall(text[first:m.end()])
            if not words or not re.search(rf"[{_UP}]", text[first:m.end()]) or ("value" in street.groupindex and all(_plain_word(language, w) for w in words)):
                continue
            at = end = m.end()
            names, kind_before = 0, "house"
            for _ in range(12):
                gap = _TAIL_GAP.match(text, at)
                if not gap:
                    break
                new_line, plain = "\n" in gap.group(), gap.group() == " "
                to, kind = gap.end(), None
                for name, pattern in _TAIL:
                    part = pattern.match(text, to)
                    if part and part.end() > to and not (plain and name in ("name", "house", "between") and kind_before != "code") and not (new_line and name in ("house", "between")):
                        kind = name
                        break
                if not kind or re.match(r"[ ]?:", text[part.end():part.end() + 2]):
                    break
                if kind == "name":
                    plain_words = all(w.lower() in language.ordinary for w in _TOKEN.findall(part.group()) if len(w) > 1)
                    names += 1
                    if plain_words or names > 5 or (new_line and not re.match(rf"[^\n]{{0,40}}{_TAIL_CODE}", text[to:to + 60])):
                        break
                at = end = part.end()
                kind_before = kind
                if text[end:end + 1] == ")" and "(" in text[first:end]:
                    at = end = end + 1
            yield Match(first, end, "LOCATION", 0.9, "address_own_language")


def find_in_own_language(text: str, people: Iterable[Tuple[int, int]], phones: Iterable[int] = ()) -> List[Match]:
    language = language_of(text)
    if not language:
        return []
    out = list(_people(text, language, list(people))) + list(_addresses(text, language))
    born = [m.start() for m in re.finditer(language.born.pattern.split(")(?![^\\W_])")[0] + ")(?![^\\W_])", text, re.IGNORECASE)] if language.answer.search(text) else []
    for m in language.born.finditer(text):
        out.append(Match(m.start("value"), m.end("value"), "DATE_TIME", 0.9, "birth_date"))
    for m in language.answer.finditer(text):
        if any(0 < m.start() - b < 400 for b in born):
            out.append(Match(m.start("value"), m.end("value"), "DATE_TIME", 0.85, "birth_date"))
    for pattern, kind, name in ((language.national, "NATIONAL_ID", "labelled_national"), (language.staff, "EMPLOYEE_ID", "labelled_staff"), (language.case, "ID", "labelled_case")):
        for m in pattern.finditer(text):
            if not re.fullmatch(r"(?:19|20)\d\d|\d{1,2}", m["value"]) and not re.fullmatch(r"\d{4}-\d\d-\d\d", m["value"]):
                out.append(Match(m.start("value"), m.end("value"), kind, 0.9, name))
    for m in _BRAZIL.finditer(text) if language.code == "pt" else ():
        start = max(0, m.start() - 160)
        if head := _BRAZIL_HEAD.search(text[text.rfind("\n", 0, m.start()) + 1 if text.rfind("\n", start, m.start()) >= 0 else start:m.start()]):
            out.append(Match(m.start() - len(head.group()), m.end(), "LOCATION", 0.9, "address_own_language"))
    for m in _ANY_NUMBER.finditer(text):
        if not re.fullmatch(r"(?:\d{1,4}[./\-]){2}\d{2,4}", m["value"]):
            out.append(Match(m.start("value"), m.end("value"), "ID", 0.9, "labelled_number"))
    for m in language.things.finditer(text):
        value, digits = m["value"], sum(c.isdigit() for c in m["value"])
        if not _AMOUNT.fullmatch(value) and digits >= (4 if m["staff"] and not re.fullmatch(r"(?:19|20)\d\d", value) else 5):
            out.append(Match(m.start("value"), m.end("value"), "EMPLOYEE_ID" if m["staff"] else "ID", 0.85, "numbered_thing"))
    out += access_cards(text)
    for kind, name, pattern in language.more:
        for m in pattern.finditer(text):
            if not _AMOUNT.fullmatch(m["value"]) and not _DAY_OR_YEAR.fullmatch(m["value"]) or name == "labelled_licence" and re.search("[:/]", text[m.start():m.start("value")]):
                out.append(Match(m.start("value"), m.end("value"), kind, 0.9, name))
    for m in _LOGIN.finditer(text):
        if not _plain_word(language, m["value"]) and not _everyday(m["value"]):
            out.append(Match(m.start("value"), m.end("value"), "USERNAME", 0.9, "labelled_username"))
    for m in language.call.finditer(text):
        if 7 <= sum(c.isdigit() for c in m["value"]) <= 14 and not _AMOUNT.fullmatch(m["value"]):
            out.append(Match(m.start("value"), m.end("value"), "PHONE_NUMBER", 0.9, "phone_after_word"))
    for m in _ACCOUNT.finditer(text):
        out.append(Match(m.start("value"), m.end("value"), "BANK_NUMBER", 0.9, "labelled_account"))
    for m in _USER.finditer(text):
        if not all(_plain_word(language, w) for w in re.findall(r"[^\W\d_]{2,}", m["value"])):
            out.append(Match(m.start("value"), m.end("value"), "USERNAME", 0.9, "labelled_username"))
    for m in _COURT_FILE.finditer(text):
        out.append(Match(m.start(), m.end(), "ID", 0.9, "court_file"))
    for m in re.finditer(r"(?<![\w+.\-])08(?:0[0-9]|[1-9]\d)[ .]\d\d[ .]\d\d[ .]\d\d(?![\w]|[.,]\d)", text) if language.code == "fr" else ():
        out.append(Match(m.start(), m.end(), "PHONE_NUMBER", 0.85, "free_phone"))
    for end in set(phones):
        if m := language.extension.match(text, end):
            out.append(Match(m.start() + len(m.group()) - len(m.group().lstrip(" ,/(")), m.end(), "PHONE_NUMBER", 0.9, "phone_extension"))
    return out
