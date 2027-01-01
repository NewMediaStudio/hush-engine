"""Whole postal addresses, from the house number to the postcode or country.

A street is recognised by its build, not by a list of streets: a number, one or
more names, and a street word. The street word can be rare ("8573 Doral Shoals"),
so rare ones, and streets without any, need a second sign: a flat number, a
town with a postcode, or words such as "address:" or "lives at" before them.
From the street the parser then reads on, part by part, through flat, town,
region, postcode and country, and keeps what fits.
"""

import re
from functools import lru_cache
from typing import Iterator, List, Optional

from hush_engine.data.names_database import get_names_database

from .names_addresses import _MONTH, _REGIONS, _STATE_NAMES, _everyday_words
from .structured import Match

# Every capital letter of the Latin alphabets: Łukasz, Đặng, Özgür, Čapek
_UP = "A-Z" + "".join(c for c in map(chr, [*range(0xC0, 0x250), *range(0x1E00, 0x1F00)]) if c.isupper())
_CAP = rf"[{_UP}][^\W\d_]*(?:['’\-.][^\W\d_]+){{0,6}}"
_WORD = rf"[{_UP}][^\W\d_]*"
_NUMBER = r"(?:\d{1,6}(?:[ ]?[A-Za-z](?![\w'’.]))?(?:[ ]?[-/–][ ]?\d{1,5}[A-Za-z]?){0,2}(?:[ ](?:½|1/2))?(?![\w.%°]|,\d))"
_DIRECTION = r"(?:[NSEW]{1,2}\b\.?|North|South|East|West|Northeast|Northwest|Southeast|Southwest|NORTH|SOUTH|EAST|WEST)"
# The usual ones, seldom anything else after a number and a name
_USUAL = (r"(?:Street|St|Avenue|Ave|Av|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Court|Ct|Crescent|Cres|Circle|Cir|Place|Pl|Terrace|Ter|Parkway|Pkwy|"
          r"Highway|Hwy|Square|Sq|Trail|Trl|Alley|Aly|Turnpike|Tpke|Causeway|Cswy|Freeway|Fwy|Expressway|Expy|Throughway|Motorway|Esplanade|Mews|Quay|"
          r"Close|Grove|Gardens|Row|Loop|Way)")
# All other street words of the US Postal Service (Publication 28, appendix C1), and British and Commonwealth ones
_RARE = (r"(?:Annex|Arcade|Bayou|Beach|Bend|Bluffs?|Bottom|Branch|Bridge|Brooks?|Burgs?|Bypass|Camp|Canyon|Cape|Centers?|Centres?|Circles|Cliffs?|Club|Common|"
         r"Commons|Corners?|Course|Courts|Coves?|Creek|Crest|Crossing|Crossroads?|Curve|Dale|Dam|Divide|Drives|Estates?|Extensions?|Falls?|Ferry|Fields?|"
         r"Flats?|Fords?|Forest|Forges?|Forks?|Fort|Garden|Gateways?|Glens?|Greens?|Groves|Harbors?|Harbours?|Haven|Heights|Hills?|Hollow|Inlet|Islands?|Isle|"
         r"Junctions?|Keys?|Knolls?|Lakes?|Land|Landing|Lights?|Loaf|Locks?|Lodge|Mall|Manors?|Meadows?|Mills?|Mission|Mount|Mountains?|Neck|Orchard|Oval|"
         r"Overpass|Parks?|Parkways|Pass|Passage|Paths?|Pikes?|Pines?|Plains?|Plazas?|Points?|Ports?|Prairie|Radial|Ramp|Ranch|Rapids?|Rest|Ridges?|River|Roads|"
         r"Route|Rue|Run|Shoals?|Shores?|Skyway|Springs?|Spurs?|Squares|Station|Stravenue|Stream|Streets|Summit|Trace|Tracks?|Trafficway|Trailer|Tunnel|"
         r"Underpass|Unions?|Valleys?|Viaduct|Views?|Villages?|Ville|Vista|Via|Walks?|Wall|Ways|Wells?|Rise|Side|Parade|Bank|Drove|End|Yard|Wharf|Croft|Chase|"
         r"Circuit|Promenade|Broadway|Embankment|Approach|Lookout|Stairs|Riverway|View|Hill|Park|Marg|Nagar|Salai|Chowk)")
_RARE_CAPITALS = _RARE.upper()
_NAME_WORD = rf"(?:\d{{1,3}}(?:st|nd|rd|th|ST|ND|RD|TH)|{_CAP}\.?|of|the|and|de|la|du|des|del|y)"
_UNIT = (r"(?:(?i:Apt|Apartment|Suite|Ste|Unit|Floor|Fl|Flat|Room|Rm|Studio|Bldg|Building|Tower|Block|Level|Lot|Trlr|Trailer|Penthouse|PO Box|P\.O\. Box|Box|"
         r"Appt|Piso|Etage|Bâtiment|Hinterhaus)\b\.?[ ]?(?:no\.?[ ]?|\#[ ]?)?[A-Za-z]?\d{1,6}(?:[-/]?[A-Za-z0-9]{1,4})?|"
         r"(?i:Apt|Apartment|Suite|Ste|Unit|Flat|Bldg|Building|Tower|Block|Floor|Room)\b\.?[ ]?\#?[A-Z]{1,2}|\#[ ]?\d{1,5}(?:-\d{1,4})?[A-Za-z]?|"
         r"\d{1,3}(?:st|nd|rd|th)[ ](?i:Floor)|\d{1,2}(?:[ºª°]|[oa]\b)[ ]?(?:(?i:izq|dcha|dto|esq|andar|piso|planta)\b\.?|[A-Z]\b)?|(?i:bus|bte|m|bl|sc|et|ap|esc|pta|lok|dv|dpto|int)\b\.?[ ]?\d{1,4}[A-Z]?|"
         r"(?i:Sector|Phase|Ward|District|Zone|Block|Stage)[ ]\d{1,3}[A-Z]?|\#\d{1,3}-\d{1,4}|Penthouse|PENTHOUSE|Basement|BASEMENT|Rear|Upper|Lower|Bsmt)(?![\w])")
_ENGLISH = re.compile(rf"(?:{_DIRECTION}[ ])?(?P<name>{_NAME_WORD}(?:[ ]{_NAME_WORD}){{0,4}}?)[ ](?:(?P<usual>(?i:{_USUAL}))|(?P<rare>{_RARE}|{_RARE_CAPITALS}))"
                      rf"(?:[ ](?:{_USUAL}|{_RARE}|{_RARE_CAPITALS}))?"        # "72 Old Mill Heights"
                      rf"(?!\w)\.?(?:[ ]{_DIRECTION}(?!\w))?")
_NO_STREET_WORD = re.compile(rf"(?P<name>{_NAME_WORD}(?:[ ]{_NAME_WORD}){{0,4}})(?!\w)")
_HOUSE = re.compile(rf"(?<![\w$€£#.,/\-:+]){_NUMBER}[ ](?={_DIRECTION}\b|{_NAME_WORD})|(?<=[,:])(?<!\d,)(?<!\d:){_NUMBER}[ ](?={_NAME_WORD})")

# Street word first or last in one word, number after: "Lindenstraße 12", "Calle Mayor 5", "ul. Polna 3/7"
_AFTER = re.compile(
    rf"(?<![\w\-])(?:{_WORD}(?:-{_WORD}){{0,3}}-(?:Allee|Straße|Strasse|Str\.|Weg|Platz|Ring|Ufer|Damm|Gasse)|(?:{_CAP}[ \-])?[{_UP}][^\W\d_]*(?i:straße|strasse|str\.|weg|platz|allee|gasse|ufer|damm|straat|laan|plein|gracht|kade|dijk|singel|gatan|vägen|"
    rf"gränd|vej|gade|veien|vegen|gata|katu|utca)"
    rf"|(?i:calle|c/|avenida|avda\.?|av\.|paseo|plaza|carrera|cra\.?|camino|carretera|via|viale|piazza|piazzale|corso|largo|vicolo|strada|rua|travessa|praça|alameda|"
    rf"estrada|ul\.|ulica|aleja|al\.|os\.|pl\.|jalan|jl\.|lorong|str\.|aleea|bulevardul|bd\.)[ ]?(?:(?:de|del|della|dei|da|do|das|dos|la|las|los|el|il|san|santa)[ ]){{0,2}}"
    rf"(?:{_CAP}|\d{{1,3}})(?:[ ](?:{_CAP}|de|del|la|di|da|do|e|y)){{0,4}}"
    rf"|(?:Am|An der|Auf der|Im|In der|Zum|Zur|Unter den)[ ](?:{_CAP})(?:[ ]{_CAP})?)"
    rf",?[ ](?:n[º°o]\.?[ ]?|nr\.?[ ]?|\#[ ]?|km[ ])?\d{{1,5}}(?:[ ]?[a-zA-Z](?![\w.]))?(?:[ ]?[-/][ ]?\d{{1,4}}[a-zA-Z]?)?(?![\w.]\w|\w)")
_FRENCH = re.compile(
    rf"(?<![\w.,/\-])\d{{1,5}}(?:[ ]?(?:bis|ter|quater|[a-zA-Z]))?,?[ ](?i:rue|avenue|av\.?|boulevard|bd\.?|boul\.?|place|allée|chemin|impasse|quai|cours|route|rte|square|passage|voie|"
    rf"sentier|ruelle|rond-point|faubourg|chaussée|côte|montée)[ ](?:(?:de|du|des|la|le|les|d['’]|l['’]|de l['’]|et|aux?|sur)[ ]?){{0,3}}{_CAP}(?:[ ](?:{_CAP}|de|du|des|la|le|les|et|\d{{1,4}}(?=[ ]\w))){{0,5}}")
_MILITARY = re.compile(r"(?<!\w)(?:(?:PSC|Unit|CMR|UNIT)[ ]\d{1,5}(?:,?[ ]Box[ ]\d{1,5}|,?[ ]BOX[ ]\d{1,5})?|(?:USS|USNS|USNV|USCGC)[ ]" + _CAP
                       + r"(?:[ ]" + _CAP + r")?)(?:,[ ]*|[ ]*\n[ ]*|[ ])(?:APO|FPO|DPO),?[ ](?:AA|AE|AP)[ ]\d{5}(?:-\d{4})?(?!\w)")
_PREFIX = re.compile(r"(?<!\w)(?:(?:(?i:Plot|House|Lot|Blk|Block|Door|Shop|H\.?[ ]?No|D\.?[ ]?No)\.?[ ]?)?(?:(?:No|NO|Nº|N°)\b\.?[ ]?)?)$")
_UNIT_BEFORE = re.compile(rf"(?:(?<!\w){_UNIT}[ ]*(?:,[ ]*\n?|\n|[ ]))+$", re.IGNORECASE)

_ROUTE = re.compile(rf"(?:(?:US|U\.S\.|State|County|Old|North|South|East|West|[NSEW]\.?)[ ]){{0,2}}(?i:Highway|Hwy|Route|Rte|Road|Rd|Interstate|FM|Freeway)[ ]\d{{1,4}}[A-Z]?(?!\w)(?:[ ]{_DIRECTION}(?!\w))?")
_SPELLED = re.compile(r"(?<![\w\-])(?:One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|One Hundred|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ONE HUNDRED)[ ]")
_BOX = re.compile(r"(?<!\w)(?:(?i:P\.?[ ]?O\.?[ ]?Box|Post Office Box|GPO Box|Private Bag|Locked Bag|Postfach|Postbus|Apartado(?: de Correos)?|Casilla(?: Postal)?|BP)|"
                  r"(?:RR|HC|R\.R\.)[ ]\d{1,3},?[ ](?i:Box))[ ]?(?:\#[ ]?|(?i:no\.?)[ ])?[A-Z]?\d{1,7}(?!\w)")
# A house with a name takes the place of the number: "Rose Cottage, Mill Lane"
_HOUSE_NAME = re.compile(rf"(?<![\w\-])(?:(?:The|THE)[ ])?{_CAP}(?:[ ]{_CAP}){{0,3}}?[ ](?i:House|Cottage|Court|Farm|Farmhouse|Lodge|Barn|Rectory|Vicarage|Manor|Hall|Villa|Villas|Mansions?|Chambers|Building|Tower|"
                         r"Towers|Centre|Center|Business Park|Business Centre|Industrial Estate|Trading Estate|Retail Park|Mill|Grange|Apartments)(?:[ ]*,[ ]*\n?[ \t]*|[ ]*\n[ \t]*)")
# "House 14, Road 9, Calton", "Plot No. 14, Fox Road", "Flat 2B, Fox Towers": counts if a postcode, region or country follows
_PLOT = re.compile(rf"(?<![\w\-])(?:(?i:Plot|House|Lot|Blk|Block|Door|Shop|Villa|Flat|Apartment|Apt|Unit|H\.?[ ]?No|D\.?[ ]?No)\.?[ ]?(?i:No\b\.?)?|(?:No|NO|Nº|N°)\.?)[ ]?\d{{1,5}}[ ]?[A-Z]?(?:[/\-]\d{{1,5}}[A-Z]?)?"
                   rf"(?:,[ ]*(?:(?i:Road|Street|Lane|Block|Sector|Phase|Cross)[ ]\d{{1,3}}[A-Z]?|{_CAP}(?:[ ]{_CAP}){{0,3}}(?:[ ]\d{{1,3}})?)(?=[ ]*(?:[,.;:\n)|\"']|$)|[ ][a-z]))")
# "Fox Street 45", "King Harlow Road, Bldg 7", "Ulitsa Belova, 9", "Lipova cesta 18", "Kaivotie 14": street first, then the number
_LAST_NUMBER = r"(?:,?[ ]?(?:(?i:no|nr|bldg|building|house|block|villa|unit)\b\.?[ ]?|\#)?\d{1,4}[A-Za-z]?(?:[/\-]\d{1,4}[A-Za-z]?)?)(?![\w%°]|[.,:/]\d)"
_NUMBER_LAST = re.compile(
    rf"(?<![\w\-])(?!(?:At|In|On|From|To|Near|The|Our|Address)[ ])(?:(?:{_CAP}[ ]){{1,5}}(?i:Street|St\.|Avenue|Ave\.?|Road|Rd\.?|Lane|Boulevard|Blvd\.?|Drive|Way|Square|Highway|Prospekt|Prospect|Ulitsa|Pereulok|Cesta|Ulica|Trg|Utca|Út|Tér|Sokak|Sokağı|Caddesi|Cad\.|Sok\.|Bulvar[ıi]?|Marg)"
    rf"|(?i:Ulitsa|Ul\.|Vulitsa|Vulytsia|Prospekt|Pereulok|Bulvar|Shari['’]?a?h?|Rue|Avenue|Boulevard|Jalan|Trg|Strada|Cesta)[ ](?:(?:el|al|de|la|du|des)[ \-])?{_CAP}(?:[ ](?:{_CAP}|[{_UP}]\.)){{0,3}}"
    rf"|(?:{_CAP}[ ])?[{_UP}][^\W\d_]{{3,}}(?:tie|kuja|polku|gaten|vägen|gatan|veien)){_LAST_NUMBER}")
# "resides at Lipova 12": no street word, so only after such words
_NAME_AND_NUMBER = re.compile(rf"(?<=[ :\n])(?<![\w\-])(?:(?:House|Plot|Villa)[ ](?i:no)\.?[ ]\d{{1,4}},[ ](?:{_CAP}(?:[ ]{_CAP}){{0,3}}|[A-Z]-\d{{1,3}}(?:/\d{{1,3}})?)|{_CAP}(?:[ ]{_CAP}){{0,3}},?[ ]\d{{1,4}}[a-zA-Z]?)(?![\w%°\-]|[.,:/]\d)")
# "12 Fox-ro", "Yeonmu-daero 80": Korean streets
_KOREAN = re.compile(rf"(?<![\w\-])(?:\d{{1,4}}(?:-\d{{1,3}})?,?[ ](?:{_WORD}-)+(?:ro|gil|daero)(?![\w\-])|(?:{_WORD}-)+(?:ro|gil|daero)(?:[ ]\d{{1,3}}(?:beon)?-gil)?,?[ ]\d{{1,4}}(?:-\d{{1,3}})?(?![\w\-]))")
# "Calwick 5 B 12, 00456 Calton": no street word, but the postcode and the town stand right behind
_BEFORE_CODE = re.compile(rf"(?<![\w\-]){_CAP}(?:[ ]{_CAP}){{0,2}}[ ]\d{{1,3}}(?:[ ]?[a-zA-Z](?:[ ]\d{{1,3}})?)?(?=[ ]*(?:,[ ]*\n?|\n)[ ]*(?:\d{{5}}|\d{{3}}[ ]\d{{2}}|\d{{2}}-\d{{3}})[ ]{_CAP})")
_HOUSE_NUMBER = re.compile(rf"{_NUMBER}[ ]")

# What can follow a street
_PLACE = (rf"{_CAP}(?:(?<=St)\.|(?<=[MF]t)\.)?(?:[ \-](?:(?:of|on|upon|de|del|della|la|le|les|sur|the|under|am|an|der|den|en|i|do|da|in|by|next)[ \-]){{0,2}}{_CAP}\.?){{0,5}}"
          r"(?<=[^\W\d_.])")
_CODE = (r"(?:\d{5}-\d{3,4}|\d{4}-\d{3}|\d{2}-\d{3}|\d{3}-\d{4}|\d{5,6}|\d{3}[ ]\d{2,3}|\d{4}[ ]?[A-Z]{2}|[A-Z]{1,2}-\d{4,5}|[A-Z]{1,2}\d[A-Z\d]?[ ]?\d[A-Z]{2}|"
         r"[A-Za-z]\d[A-Za-z][ -]?\d[A-Za-z]\d|\d{4})(?![\w%]|[.,/]\d)")
_COUNTRY = (r"(?:USA|U\.S\.A\.|U\.S\.|US|UK|U\.K\.|United States(?: of America)?|United Kingdom|Great Britain|England|Scotland|Wales|Northern Ireland|Ireland|Canada|Australia|"
            r"New Zealand|Germany|Deutschland|France|Spain|España|Italy|Italia|Portugal|Netherlands|The Netherlands|Nederland|Belgium|Belgique|Switzerland|Schweiz|Suisse|Austria|"
            r"Österreich|Sweden|Sverige|Norway|Norge|Denmark|Danmark|Finland|Poland|Polska|Czech Republic|Mexico|México|Brazil|Brasil|Argentina|Chile|Colombia|Peru|India|"
            r"Pakistan|Singapore|Malaysia|Philippines|Indonesia|Japan|China|South Africa|Nigeria|Kenya|Israel|Turkey|Greece|Hungary|Romania)(?!\w)")
_REGION = r"(?:(?:" + "|".join(_REGIONS.split()) + r"|CDMX|WALES|ENGLAND)(?!\w)|(?i:" + _STATE_NAMES + r"|New South Wales|Queensland|Victoria|Tasmania|South Australia|Western Australia|Australian Capital Territory|Northern Territory)(?!\w))"
_GAP = re.compile(r"[ ]*,[ ]*\n?[ \t]*|[ ]*\n[ \t]*|[ ]+[-–][ ]+|[ ]+")
_PARTS = [(kind, re.compile(pattern)) for kind, pattern in [
    ("unit", _UNIT),
    ("sure", rf"{_PLACE}[ ]*(?:,[ ]*\n?|\n)[ \t]*{_PLACE}[ ]*(?:,[ ]*\n?|\n)[ \t]*[A-Z]{{1,2}}\d[A-Z\d]?[ ]?\d[A-Z]{{2}}(?!\w)"),
    ("sure", rf"{_PLACE}[ ]*,?[ ]*\(?{_REGION}\)?\.?,?[ ]*{_CODE}"),
    ("sure", rf"{_REGION}\.?,?[ ]+{_CODE}"),
    ("region", rf"(?:Co\.|County)[ ]{_CAP}"),
    ("region", _REGION),
    ("sure", rf"{_CODE}(?:[ ]+|,[ ]*){_PLACE}(?:[ ]\({_CAP}\))?"),
    ("sure", rf"{_PLACE}[ ]*,?[ ]+{_CODE}"),
    ("sure", rf"{_PLACE}(?:[ ]*,[ ]*|[ ]+){_REGION}"),
    ("country", _COUNTRY),
    ("code", _CODE),
    ("place", _PLACE),
]]
_WORDS_BEFORE = re.compile(
    r"(?:\b(?:address|residence|location|premises|property|street|adresse|dirección|indirizzo|endereço|anschrift|site|venue|pick-?up|drop-?off|deliver(?:y|ed)?(?: to)?|ship(?:ped)? to|"
    r"bill(?:ed)? to|mail(?:ed)? to|return to)[ _\w]{0,12}[ \t]*(?:[:=|\t–-]|\bis\b|\bwas\b|\bas\b|<?>)+[ \t]*[\"'(\[]?|"
    r"\b(?:liv(?:es?|ed|ing)|resid(?:es?|ed|ing)|located|situated|stay(?:s|ed|ing)?|born|moved|office|house|home|apartment|flat|property|shop|store|branch|building)[ ](?:at|to|on|in)[ ])$", re.IGNORECASE)
_PREPOSITION = re.compile(r"\b(?:at|to|from|near|outside|behind|opposite|of|on|for|is|was)[ ]$", re.IGNORECASE)
_NO_PLACE = re.compile(r"(?i:(?:phone|tel|mobile|cell|fax|email|e-mail|dob|ssn|date|name|attn|attention|contact|re|dear|total|amount|account|order|invoice|status|notes?|and|or|but|"
                       r"the|who|which|where|please|since|because|when|if|then|she|he|they|it|we|i|mr|mrs|ms|dr)\b)")


@lru_cache(maxsize=4096)
def _everyday(word: str) -> bool:
    return word.lower() in _everyday_words()


def _read_on(text: str, at: int) -> "tuple[int, bool]":
    """How far the address goes from the end of its street, and whether a postcode, region or flat confirms it."""
    end, confirmed, line_of_place, places = at, False, None, 0
    while gap := _GAP.match(text, at):
        same_line, comma = "\n" not in gap.group(), "," in gap.group() or "-" in gap.group() or "–" in gap.group()
        for kind, pattern in _PARTS:
            m = pattern.match(text, gap.end())
            if not m or text[m.end():m.end() + 1].isalnum():
                continue
            loose = kind == "place" and not comma and same_line and not any(_everyday(w) and w.lower() not in _PLACE_WORDS for w in re.findall(r"[^\W\d_]+", m.group()))
            if not loose and kind in ("place", "region", "code") and not (comma or not same_line) or kind == "country" and not (comma or confirmed):
                continue
            # "2,400" and a year are no postcode
            if kind == "code" and re.fullmatch(r"(?:19|20)\d\d|\d{4}", m.group()):
                continue
            # Without a comma only a full postcode or a region in capitals counts: "12 Fox Street Calton 84594"
            if kind == "sure" and not comma and same_line and not re.search(r"\d{5}|\d[A-Z]{2}$|^\d{4} ?[A-Z]{2}\b|" + _REGION + r"(?:$|[ ,]+" + _CODE + ")", m.group()):
                continue
            if _NO_PLACE.match(m.group()) or re.match(r"[ \t]*[:=@]", text[m.end():m.end() + 3]):
                continue
            break
        else:
            break
        at = m.end()
        if kind == "place":
            word = m.group().split()[0]
            places += 1
            if _MONTH.match(word) or places > 3 or (places > 1 and not comma and same_line):
                break
            if places > 1:
                continue    # a second or third one, "Calton, Port Calton", only if a postcode or country follows
            line_of_place = gap.start()
            if same_line:
                # "12 Fox Street, Anna said": a person, not a town
                person = " " not in m.group() and get_names_database().is_first_name(m.group()) and re.match(r"[ ][a-z]", text[at:at + 2])
                if person or len(m.group().split()) > 1 and all(_everyday(w) for w in m.group().split()):
                    break
                end = at
            continue        # on a line of its own, only if more follows
        if kind == "unit" or kind != "country":
            confirmed = True
        end = at
        if kind == "country":
            break
    return end, confirmed


_IN_TOWN = re.compile(rf",?[ ](?:in|near|outside)[ ](?P<town>{_PLACE})")


def _starts(text: str) -> Iterator["tuple[int, int, str]"]:
    for m in _HOUSE.finditer(text):
        street = _ENGLISH.match(text, m.end())
        if street:
            yield m.start(), street.end(), "usual" if street["usual"] else "rare"
        street = _NO_STREET_WORD.match(text, m.end())
        if street:
            # Shortest first is wrong here: the town may stand right after a comma, never inside
            yield m.start(), street.end(), "none"
        if street := _ROUTE.match(text, m.end()):
            yield m.start(), street.end(), "rare"
    for m in _SPELLED.finditer(text):
        if street := _ENGLISH.match(text, m.end()):
            yield m.start(), street.end(), "rare"
    for m in _BOX.finditer(text):
        yield m.start(), m.end(), "usual"
    for m in _HOUSE_NAME.finditer(text):
        number = _HOUSE_NUMBER.match(text, m.end())
        if street := _ENGLISH.match(text, number.end() if number else m.end()):
            yield m.start(), street.end(), "usual"
    for m in _AFTER.finditer(text):
        yield m.start(), m.end(), "foreign"
    for m in _PLOT.finditer(text):
        yield m.start(), m.end(), "plot"
    for m in _NUMBER_LAST.finditer(text):
        yield m.start(), m.end(), "number_last"
    for m in _NAME_AND_NUMBER.finditer(text):
        yield m.start(), m.end(), "only_named"
    for m in _KOREAN.finditer(text):
        yield m.start(), m.end(), "foreign"
    for m in _BEFORE_CODE.finditer(text):
        yield m.start(), m.end(), "plot"
    for m in _FRENCH.finditer(text):
        yield m.start(), m.end(), "foreign"


def find_addresses(text: str) -> List[Match]:
    found: List[Match] = []
    for start, street_end, kind in _starts(text):
        end, confirmed = _read_on(text, street_end)
        street = text[start:street_end]
        number, _, name = street.partition(" ")
        before = text[max(0, start - 45):start]
        labelled = bool(_WORDS_BEFORE.search(before))
        names = [w for w in re.findall(r"[^\W\d_]{2,}", street if kind in ("foreign", "plot", "number_last", "only_named") else name)]
        unusual = any(not _everyday(w) for w in (names[:-1] if kind == "rare" else names))
        year = bool(re.fullmatch(r"(?:19|20)\d\d", number))
        if _MONTH.match(name.strip()):
            continue
        # "walked Wall Street 5 times" goes on, an address stops
        stops = bool(re.match(r"[ \t]*(?:[.,;:)\"'|<\]\n*]|$)|[ ](?:in|is|was|has|and|for|with)\b", text[street_end:street_end + 6]))
        if kind == "rare":
            ok = confirmed or labelled or (unusual and not year) or (_PREPOSITION.search(before) and len(number) > 1 and not year)
        elif kind == "plot":
            ok = (confirmed and end > street_end) or bool("," in street and unusual and (labelled or _PREPOSITION.search(before) or re.search(rf"[ ](?:{_USUAL}|Extension|Phase[ ]\d+)$", street)))
        elif kind == "only_named":
            ok = bool(re.match(r"(?i:house|plot|villa) no", street)) or (labelled and unusual and stops and not year)
        elif kind == "number_last":
            ok = confirmed or labelled or (stops and unusual)
        elif kind == "none":
            ok = (confirmed and end > street_end and (unusual or labelled or len(number) > 2)) or (labelled and not year)
        elif kind == "foreign":
            ok = confirmed or labelled or unusual or _PREPOSITION.search(before)
        else:
            ok = True
        if not ok:
            continue
        # "17 Fox Dr 103, Calton", "at 88 Fox Ln 1873": a flat with no word before it
        if kind == "usual" and (flat := re.compile(r"[ ]\d{1,4}[A-Z]?(?=[,;)\n]|\.(?:[ \n]|$)|$)" if not (labelled or _PREPOSITION.search(before)) else r"[ ]\d{1,4}[A-Z]?(?![\w%:/]|[.,]\d)").match(text, street_end)):
            end = max(end, _read_on(text, flat.end())[0])
        if kind not in ("plot", "number_last", "only_named") and (prefix := _PREFIX.search(text[max(0, start - 14):start])):
            start -= len(prefix.group())
        # "Flat 3, 12 Rose Lane"
        if flat := _UNIT_BEFORE.search(text[max(0, start - 40):start]):
            start -= len(flat.group())
        found.append(Match(start, end, "LOCATION", 0.9, "whole_address"))
        # "at 12 Rose Lane in Calton"
        town = _IN_TOWN.match(text, end)
        if town and not _MONTH.match(town["town"]) and not _NO_PLACE.match(town["town"]):
            found.append(Match(*town.span("town"), "LOCATION", 0.85, "town"))
    found += [Match(m.start(), m.end(), "LOCATION", 0.9, "military_address") for m in _MILITARY.finditer(text)]
    return found


_PLACE_WORDS = ("new|port|lake|north|south|east|west|saint|st|mount|fort|san|santa|los|las|el|la|le|great|little|upper|lower|old|isle|sea|n|s|e|w|ne|nw|se|sw|o|"
                "calle|avenida|via|piazza|rua|rue|avenue|der|den").split("|")
_LOWER_WORD = re.compile(r"(?<![\w@./])[^\W\d_A-Z]+")
_LOWER_CODE = re.compile(r"(?<![\w@./\-])(?:[a-z]{1,2}\d[a-z\d]?[ ]?\d[a-z]{2}|[a-z]\d[a-z][ -]?\d[a-z]\d|(?<=\d{4}[ ])[a-z]{2})(?!\w)")
_REGION_AND_WORD = {"in", "or", "me", "hi", "ok", "oh", "on", "as", "de", "la", "id", "pa", "ma", "al", "us"}
_LOWER_REGION = re.compile(r"(?<=[, ])(?:usa?|uk|" + "|".join(_REGIONS.lower().split()) + r")(?=[ ]+\d{5}|[ ]+[a-z]\d[a-z][ -]?\d|[ ]*(?:$|[,.;\n\t)\"|]))|"
                           r"(?<=, )(?:usa|uk|" + "|".join(c for c in _REGIONS.lower().split() if c not in _REGION_AND_WORD) + r")(?!\w)")
_LOWER_STREET = re.compile(rf"(?<![\w$€£#.,/\-:]){_NUMBER}(?:[ ][^\W\d_][\w'’\-.]*){{1,3}}?[ ](?i:{_USUAL}|{_RARE})(?!\w)")


def _with_capitals(text: str) -> str:
    """The text as if names of places had their capitals. Everyday words keep theirs small."""
    letters = list(text)

    def raise_first(m):
        letters[m.start()] = m.group()[0].upper() if len(m.group()[0].upper()) == 1 else m.group()[0]

    def raise_all(m):
        letters[m.start():m.end()] = m.group().upper()

    for m in _LOWER_WORD.finditer(text):
        if m.group() in _PLACE_WORDS or not _everyday(m.group()):
            raise_first(m)
    for street in _LOWER_STREET.finditer(text):
        for m in _LOWER_WORD.finditer(text, street.start(), street.end()):
            raise_first(m)
    for m in [*_LOWER_CODE.finditer(text), *_LOWER_REGION.finditer(text)]:
        raise_all(m)
    return "".join(letters)


# Marks between the parts of an address in data: vCard, X12, HL7, HTML, JSON and "Street / Town"
_DATA_MARK = re.compile(r"~\r?\n?N[1-4]\*|(?<!\w)N[1-4]\*|\^+|<br[ ]?/?>\n?|\\r?\\?n|[\"'],\s*[\"']|[;*]| [/|·•] ")


def _as_commas(text: str) -> str:
    """The same text, at the same length, with commas for these marks."""
    return _DATA_MARK.sub(lambda m: "," + " " * (len(m.group()) - 1), text)


def whole_addresses(text: str, unwrapped: Optional[str] = None) -> List[Match]:
    letters = [c for c in text if c.isalpha()]
    if len(letters) > 20 and sum(c.islower() for c in letters) < 0.2 * len(letters):
        # In capitals every word looks like a name, so work out which ones are
        text = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
        text = _with_capitals(text)
        return find_addresses(text) + (find_addresses(_as_commas(text)) if _DATA_MARK.search(text) else [])
    found = find_addresses(text)
    if _DATA_MARK.search(text):
        found += find_addresses(_as_commas(text))
    if "\n" in text:     # narrow columns too, where the caller joins only long lines
        unwrapped = re.sub(r"(?<=[^\n]{30})\n(?=[^\s\-*•])", " ", text)
    if unwrapped is not None and unwrapped != text:
        found += find_addresses(unwrapped)
    if any(c.isdigit() for c in text):
        found += [m for m in find_addresses(_with_capitals(text)) if text[m.start:m.end].islower()]
    return list(dict.fromkeys(found))
