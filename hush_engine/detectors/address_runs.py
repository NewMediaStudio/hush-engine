"""The rest of an address of which some parts were found.

An address is a run of short parts with commas, line ends or " - " between them. Where the
engine is sure of one part (a street, a postcode with its town), the parts beside it are read
too: a flat, a floor, a building, a district, a region, a postcode, a country. What lies between
two sure parts belongs to the address as well. Reading stops at the first word of a sentence.
"""

import re
from bisect import bisect_right
from typing import Iterable, Iterator, List, Optional, Tuple

from ..data.cities_database import get_cities_db
from .addresses import _CODE, _COUNTRY, _RARE, _REGION, _USUAL
from .context_evidence import _country_at
from .structured import _MONTH, Match

_UP = "A-ZÀ-ÖØ-ÞĀĂĄĆČĎĐĒĘĚĞĢĪİĶŁĽĻŃŇŅŌŐŒŘŚŠŞȘŤȚŪŮŰŲŴŶŹŽŻ"
_CAP = rf"[{_UP}][^\W\d_]*(?:['’\-.][^\W\d_]+)*\.?"
_SMALL = r"(?:de|del|della|di|da|do|dos|das|du|des|la|le|les|el|al|of|on|upon|the|and|&|van|von|der|den|am|an|im|sur|sous|bis|ter|y|e|köz|utca|ulica|út)"
_GAP = re.compile(r"[ ]?,[ ]?(?:\n[ \t]*)?|[ ]?\n[ \t]*|[ ]{1,2}[-–][ ]|[ ]?/[ ]?(?=\D)|\.[ ](?=[IVX]+[./])")
# "Al Barsha 2", "Melati No. 48" of which the number was left
_TAIL = re.compile(rf"-{_CAP}|(?:[ ]{_CAP}){{1,2}}(?=[ ]?,[ ]|[ ][-–][ ]\d)|" r"\.?[ ]\d{1,4}[A-Za-z]?(?=[ ]?(?:[,\n]|$))")
_NO = r"(?:(?:No|NO|no|Nr|nr|Nº|nº|N°|n°|№|#)[.:]?[ ]?)"
_UNIT = (r"(?i:flat|apartment|apartments|apto?|unit|suite|ste|studio|room|rm|floor|fl|level|lvl|storey|block|blk|building|bldg|tower|wing|house|villa|plot|lot|sector|phase|stage|pocket|gate|entrance|"
         r"door|shop|office|bureau|desk|dept|department|stairs?|staircase|penthouse|basement|b[âa]timent|b[âa]t|r[ée]sidence|appartement|appt|escalier|[ée]tage|porte|hall|piso|planta|puerta|escalera|esc|portal|bloque|"
         r"edificio|edif[íi]cio|ed|departamento|depto|dpto|interior|int|interno|scala|palazzina|andar|sala|bloco|casa|colonia|col|fracc|quadra|lote|haus|hinterhaus|vorderhaus|seitenfl[üu]gel|aufgang|wohnung|whg|og|eg|dg|"
         r"stock|etage|huis|verdieping|bus|daire|kat|blok|apartman|mahallesi|mah|d|kv|korp|str|stroenie|pod[ʺ']?ezd|lok|lokal|m|klatka|emelet|ajt[óo]|ph|soi|moo|rt|rw|kel|kec|road|street|st|lane|cross|main|ward|cluster|"
         r"township|taluk|tehsil|dist|district|near|opp|opposite|behind|beside|next to|c/o|rd|poste restante|cedex|kilometre|km)")
# "Flat 3B", "2. OG", "3rd floor", "RT 04/RW 07", "Near City Hospital", "H-48", "II/6"
_ONE_UNIT = (
    rf"(?:{_UNIT}\b\.?(?:[ ]?{_NO})?(?:[ ](?:{_CAP}|{_SMALL}\b)){{0,4}}(?:[ \-]?(?:\d{{1,5}}[A-Za-z]?|[A-Z]\d{{0,3}}|[IVX]{{1,5}})(?:[/\-][A-Z0-9]{{1,5}}(?:[ ]\d{{1,3}})?)?\.?)?|"
    rf"(?:\d{{1,3}}(?:st|nd|rd|th|er|e|ème|º|ª|°|\.)?|[{_UP}][\w\-]+)[ ]{_UNIT}\b\.?|"
    rf"(?:Of(?=\.)|of(?=\.)|Cra|Esq|entr|fl|bl|sc|ap|nr|Nr|jud|Brgy|Barangay|Box|BOX|Ward|Zona|tv|th)\.?[ ](?:\d{{1,5}}[A-Za-z]?|[A-Z](?![\w.])|(?<=jud\.[ ]){_CAP}|(?<=Brgy\.[ ]){_CAP}(?:[ ]{_CAP}){{0,2}})|"
    rf"\d{{1,2}}[.]?[ºª°oa]?[ ](?:tv|th|mf|kl|[EeDd]sq|[Dd]to|[Dd]cha|[Ii]zq)\b\.?|\d{{1,2}}[nrta][ ]\d{{1,2}}[a-z]|\d{{1,4}}F|{_CAP}-(?:gu|dong|ro|gil|si|myeon|eup|ku|cho|shi)\b|{_CAP}(?:[ ]{_CAP})?[ ](?:Ward|District|Province|Region|Governorate|Plaza|Tower|House|Gardens)|"
    rf"[A-Z]{{1,2}}[\-/]?\d{{1,4}}(?:/\d{{1,3}})?[A-Z]?|[IVX]{{1,5}}[./]{{1,2}}[ ]?\d{{1,3}}\.?|{_NO}\d{{1,5}}[A-Za-z]?(?:[/\-]\d{{1,4}})?|\d{{1,4}}[A-Z]?(?:[/\-]\d{{1,4}}[A-Z]?)?)(?![\w%]|[.,:]\d)")
_A_UNIT = re.compile(rf"{_ONE_UNIT}(?:[ ]{_ONE_UNIT})?")
_A_CODE = re.compile(rf"(?:(?:{_CAP}[ ]){{0,2}}(?:{_CODE}|[A-Z]{{1,2}}-?\d{{4,5}}|\d{{3}}[ ]\d\d|\d{{3}}(?=[ ][{_UP}])|\d{{4,7}}|[A-Z]\d[A-Z0-9][ ][A-Z0-9]{{4}}|[A-Z]{{1,2}}\d[A-Z\d]?[ ]?\d[A-Z]{{2}})(?:(?:[ ](?!and|&){_SMALL}){{0,2}}[ ]{_CAP}){{0,4}}(?:[ ]\d{{1,2}})?)(?![\w%]|[.,:]\d)")
_A_REGION = re.compile(rf"(?:{_REGION}|{_COUNTRY})(?![\w'’])")
# "Bajcsy köz 7", "Kossuth Lajos utca 48", "12 Mill End"
_A_STREET = re.compile(rf"(?:{_CAP}(?:[ ][a-zà-ž]{{3,6}}(?=[ ][{_UP}]))?(?:[ ](?:{_CAP}|{_SMALL}\b)){{0,4}}[ ]{_NO}?\d{{1,4}}[a-zA-Z]?(?:[/\-](?:\d{{1,4}}|[IVX]{{1,4}})[a-zA-Z]?){{0,3}}\.?|\d{{1,5}}[A-Za-z]?,?[ ]{_CAP}(?:(?:[ ]{_SMALL}){{0,2}}[ ]{_CAP}){{0,4}}(?:[ ]\d{{1,3}}-\d{{1,3}})?)(?![\w%])")
_A_NAME = re.compile(rf"{_CAP}(?:(?:[ ]{_SMALL}){{0,2}}[ \-]{_CAP}){{0,4}}(?:[ ]\d{{1,3}}[A-Z]?)?(?![\w'’])")
_COUNTED = re.compile(r"(?i:chapter|page|day|week|version|figure|table|gate|flight|lesson|grade|match|group|season|episode|part|volume|step|section|article|item|question|window|iphone|round|team|channel|track|size|type|class|model|year|top|"
                      r"highway|covid|apollo|formula|windows|task|note|form|exhibit|appendix|line|rule|act|title|order|invoice|case|ticket)\b")
_NO_PART = re.compile(rf"(?:{_MONTH})\b|(?i:phone|tel(?![ ]Aviv)|mobile|cell|fax|email|e-mail|dob|ssn|date|attn|dear|hi|hello|total|amount|invoice|order|account|customer|patient|id|mr|mrs|ms|dr|prof|miss|sir|regards|best|thanks|thank|"
                      r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|he|she|it|we|they|you|i|this|that|these|those|his|her|our|your|my|please|contact|call|note|from|to|and|but|or|if|when|signed|by|age|aged|born)\b")
_TOWN_WORD = rf"(?:St\.|Mt\.|Ft\.|{_CAP[:-3]})"
_TOWN = rf"{_TOWN_WORD}(?:[ \-](?:{_TOWN_WORD}|{_SMALL}\b)){{0,3}}"
# "07 Marsh ford, Lake Annmouth", "Studio 3 Holt mews": the street word in small letters
_SMALL_STREET = re.compile(
    rf"(?<![\w.,$€£#\-/])(?:(?i:flat|studio|unit|apt|suite)\.?[ ]\d{{1,4}}[a-z]?,?[ ])?(?P<no>\d{{1,5}}[a-zA-Z]?,?[ ])?{_CAP}(?:[ ]{_CAP})?[ ](?P<word>(?-i:[a-z]{{3,11}}))(?P<town>,[ ]{_TOWN}(?![\w'’]))?(?!\w)")
_STREET_WORD = re.compile(rf"(?:{_USUAL}|{_RARE}|stravenue|landing|lodge|lodges|ramp|spurs?|underpass|throughway|trafficway|unions?|well|wells|vista|ville|via|walks?|wall|ways?|yard)", re.IGNORECASE)
_UNIT_BEFORE = re.compile(rf"(?<![\w\-])(?:(?i:flat|studio|apt|apartment|unit|suite|shop|plot|house|villa|door|room|office|block)\.?[ ]{_NO}?(?:\d{{1,4}}[a-z]?,?[ ])?|(?i:h\.?[ ]?no|no|nr)\.?[ ])$")
_PLACE_TYPES = {"LOCATION", "ADDRESS"}


def _end(text: str, at: int) -> bool:
    """After the last part: a mark, the end, or a sentence that goes on in small letters."""
    return bool(re.match(r"[ ]?(?:[,.;:)\]\"'|<*}\n]|$|[-–][ ])|[ ]+[a-z(|]", text[at:at + 3]))


def _part_after(text: str, at: int, known) -> Optional[int]:
    if _NO_PART.match(text, at) and not known(at):
        return None
    if (country := _country_at(text, at)) > 0 and _end(text, country):
        return country
    for pattern in (_A_CODE, _A_UNIT, _A_REGION):
        m = pattern.match(text, at)
        if m and m.end() > at and _end(text, m.end()) and not re.fullmatch(r"(?:19|20)\d\d|\d{1,3}", m.group()):
            return m.end()
    return None


def _sure(text: str, a: int, b: int) -> bool:
    piece = text[a:b]
    return any(c.isdigit() for c in piece) and sum(c.isalpha() for c in piece) >= 3


# --- Addresses of which nothing was found -------------------------------------------------------

_BEGIN = re.compile(rf"(?:^|(?<=[\n|:\"'(>\t*])[ ]{{0,2}}|(?<=[ ](?:at|to|in|of|is))[ ]|(?<=[ ](?:from|near))[ ]|(?<=[ ](?:for|and))[ ]|(?<=[,;])[ ])(?=[{_UP}0-9])", re.MULTILINE)
_DIGIT_NEAR = re.compile(r"\d")
_MONTH_IN = re.compile(rf"\b{_MONTH}\b", re.IGNORECASE)


def _whole_runs(text: str) -> Iterator[Tuple[int, int]]:
    """A house, a postcode with its town and a known country or town, one after the other."""
    cities = get_cities_db()
    done = 0
    for begin in _BEGIN.finditer(text):
        at = start = begin.end()
        if start < done or not _DIGIT_NEAR.search(text, start, start + 60) or _NO_PART.match(text, at):
            continue
        house = units = town = code = place = parts = 0
        end, names, first = start, 0, start
        while parts < 10:
            kind = None
            if (stop := _country_at(text, at)) > 0 and _end(text, stop):
                kind = "place"
            else:
                for name, pattern in (("unit", _A_UNIT), ("house", _A_STREET), ("code", _A_CODE), ("name", _A_NAME)):
                    m = pattern.match(text, at)
                    if m and m.end() - at <= 50 and _end(text, m.end()) and (units + house or not _COUNTED.match(text, at)) and not _MONTH_IN.search(m.group()):
                        kind, stop = name, m.end()
                        break
            if kind is None or (_NO_PART.match(text, at) and kind != "place"):
                break
            part = text[at:stop]
            words = re.sub(r"[\d\-/]+[A-Z]?\b|^[A-Z]{1,2}-", " ", part).strip()
            if kind == "house" and _A_CODE.fullmatch(part) and re.match(r"\d{3,6}\b", part) and house:
                kind = "code"
            if kind in ("name", "code", "house") and words and cities.is_city(words):
                place = 1
            if kind == "name":
                if not parts:
                    first = None  # A person before the address is no part of it
                names += 1
                if names > 1 and not place:
                    break
            else:
                names = 0
                if first is None:  # "Calea Victoriei, nr. 120"
                    first = start if re.match(_NO, part) else at
            house |= kind == "house"
            units += kind == "unit"
            place |= part.startswith(("jud.", "Dist.", "District"))
            code |= kind == "code" and len(re.sub(r"\D", "", part)) >= 3
            place |= kind == "place"
            town |= kind == "code" and len(words) >= 4 and words.replace(" ", "").isalpha()
            parts += 1
            if kind != "name" or cities.is_city(words):
                end = stop
            gap = _GAP.match(text, stop)
            if not gap:
                break
            at = gap.end()
        # A house alone with a town could be a result or a date; it takes three signs
        if parts >= 2 and (place or units >= 4 or (house + units >= 2 and units and town)) and (house or units) and house + min(units, 2) + code + place >= 3 and sum(c.isdigit() for c in text[start:end]) >= 2:
            yield start if first is None else first, end
            done = end


def _small_streets(text: str) -> Iterator[Tuple[int, int]]:
    for m in _SMALL_STREET.finditer(text):
        if (m["no"] or m["town"]) and _STREET_WORD.fullmatch(m["word"]) and not _NO_PART.match(text, m.start()) and not (m["town"] and _NO_PART.match(m["town"][2:])):
            if m["no"] or _end(text, m.end()):
                yield m.start(), m.end()


def address_runs(text: str, found: Iterable) -> Iterator[Match]:
    small = list(_small_streets(text))
    for a, b in small:
        yield Match(a, b, "LOCATION", 0.85, "address_small_street")
    for a, b in _whole_runs(text):
        small.append((a, b))
        yield Match(a, b, "LOCATION", 0.85, "address_in_parts")
    spans = sorted({(m.start, m.end) for m in found if m.entity_type in _PLACE_TYPES and m.end - m.start >= 2} | set(small))
    if not spans:
        return
    whole: List[List[int]] = []
    for a, b in spans:  # Join what overlaps or only has a space between
        if whole and a <= whole[-1][1] + 1 and not text[whole[-1][1]:a].strip(" "):
            whole[-1][1] = max(whole[-1][1], b)
        else:
            whole.append([a, b])
    starts = [a for a, _ in whole]

    def known(at: int) -> Optional[int]:
        """Where a part that was found ends, if one covers this place."""
        i = bisect_right(starts, at) - 1
        return whole[i][1] if i >= 0 and whole[i][0] <= at < whole[i][1] else None

    done = 0
    for a, b in whole:
        if a < done:
            continue
        begin, end, sure = a, b, _sure(text, a, b)
        # Forward: known parts, parts that can be nothing else, and names between two known parts
        waiting: List[Tuple[int, int]] = []
        at = end
        for _ in range(12):
            if at == end and (tail := _TAIL.match(text, at)):
                end = at = tail.end()
            gap = _GAP.match(text, at)
            if not gap:
                # "1053 Budapest" of which only the town was found
                break
            to = gap.end()
            if (stop := known(to)) is not None:
                i = bisect_right(starts, to) - 1
                sure = sure or _sure(text, whole[i][0], whole[i][1])
                end = at = stop
                waiting = []
                continue
            stop = _part_after(text, to, known)
            if stop is None and len(waiting) < 2 and (m := _A_NAME.match(text, to)) and not _NO_PART.match(text, to) and m.end() - to <= 45:
                # A name counts only if a known part follows
                waiting.append((to, m.end()))
                at = m.end()
                # "Kec. Banani" where the known part starts inside this one
                continue
            if stop is None:
                # A known part may begin a few letters on: "40123 [Bologna]"
                i = bisect_right(starts, to)
                if i < len(starts) and starts[i] - to <= 12 and re.fullmatch(r"[\w\-./]+[ ]", text[to:starts[i]]) and any(c.isdigit() for c in text[to:starts[i]]):
                    end = at = whole[i][1]
                    continue
                break
            waiting = [] if re.search(r"\d", text[to:stop]) or stop == _country_at(text, to) else waiting
            if not waiting:
                end = stop
                sure = sure or sum(c.isdigit() for c in text[to:stop]) >= 4
            at = stop
        # Backward, part by part
        at, houses, was = begin, 0, (begin, sure)
        for _ in range(8):
            before = re.search(r"(?:^|(?<=[\n,:;|\"*(>]))[ \t]*([^\n,:;|\"*(>]{1,48})(?:[ ]?,[ ]?|[ ]?\n[ \t]*|,[ ]?\n[ \t]*|[ ][-–][ ])$", text[max(0, at - 70):at])
            if not before:
                break
            base = max(0, at - 70)
            s, e = base + before.start(1), base + before.end(1)
            piece = text[s:e]
            # "He lives at Flat 3B": the part begins after the words of the sentence
            lead = re.match(r"(?:.*?\b(?:at|to|from|in|is|was|of|on|near|for|outside|and|by|@)[ ]+)?", piece)
            fits = None
            for offset in sorted({lead.end(), 0}, reverse=True):
                for pattern in (_A_UNIT, _A_STREET, _A_CODE):
                    m = pattern.match(text, s + offset)
                    if m and m.end() == e and not _COUNTED.match(m.group()) and not _NO_PART.match(m.group()) and not re.fullmatch(r"(?:19|20)\d\d|\d{1,2}|[A-Z]\d?", m.group()):
                        fits = s + offset
                        break
                if fits is not None:
                    break
            if fits is None and at == begin and s > 0 and (m := _A_NAME.fullmatch(text, s, e)) and not _NO_PART.match(piece) and not _COUNTED.match(piece):
                at = s  # A district between a house and a town that were found: the part before it decides
                continue
            if fits is None or (not sure and not re.search(r"\d", text[fits:e])):
                break
            unit = re.match(rf"{_UNIT}\b", text[fits:e]) and e - fits >= 5
            if at != begin and not (re.search(r"\d", text[fits:e]) or known(s) or unit):
                break
            houses += 1 + bool(unit)
            begin, sure = fits, True
            at = begin
            if begin > s:
                break
        # "Table 4, Holt, Germany": one number before a country is no address
        if not was[1] and houses == 1 and begin < was[0] and text[begin:was[0]].count(",") + text[begin:was[0]].count("\n") > 1:
            begin, sure = was
        if sure and (unit := _UNIT_BEFORE.search(text[max(0, begin - 20):begin])):
            begin = max(0, begin - 20) + unit.start()
        if sure and (begin, end) != (a, b):
            yield Match(begin, end, "LOCATION", 0.85, "address_parts")
        done = max(done, end)
