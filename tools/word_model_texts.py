"""Texts to train hush_engine/detectors/word_model.py on.

`varied` swaps the names, addresses, usernames and codes in a labelled text for invented
ones, so that the model learns what stands around a value and not the value. `people` writes
short texts full of invented people, and `clean` texts without anything private.
All of it is invented here. No text comes from a test set.
"""

import ast
import json
import random
import re
import string
import sys
import sysconfig
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hush_engine  # noqa: E402

CODES = {"customer_id", "employee_id", "medical_record_number", "health_plan_beneficiary_number", "certificate_license_number",
         "unique_id", "biometric_identifier", "device_identifier", "license_plate", "vehicle_identifier", "account_number"}
SAME_SHAPE = CODES | {"national_id", "tax_id", "ssn", "pin", "bank_routing_number"}


@lru_cache(maxsize=1)
def _names():
    from hush_engine.data.names_database import get_names_database
    d = get_names_database()
    first, last = ([(k, sorted(v)) for k, v in sorted(x.items())] for x in (d.forenames_by_locale, d.surnames_by_locale))
    return first, last, sorted(d.first_names), sorted(d.last_names)


def _pick(r, by_country, everyone):
    how = r.random()
    if how < 0.35:
        return r.choice(r.choice(by_country)[1])
    if how < 0.65:
        return r.choice(everyone)
    # A name in no list: the start of one name and the end of another
    a, b = r.choice(everyone), r.choice(everyone)
    return a[:max(2, len(a) // 2)] + b[len(b) // 2:]


def _capital(name):
    return re.sub(r"[^\W\d_]+", lambda m: m[0][0].upper() + m[0][1:], name)


def first_name(r):
    first, _, every, _ = _names()
    name, how = _capital(_pick(r, first, every)), r.random()
    if how < 0.05:
        return name + r.choice("- ") + _capital(_pick(r, first, every))
    return r.choice(string.ascii_uppercase) + "." if how < 0.07 else name


PARTICLES = ["de ", "de la ", "van ", "van der ", "van den ", "von ", "di ", "da ", "dos ", "del ", "bin ", "ibn ", "ben ", "El ", "Al-", "al-", "O'", "D'",
             "Mc", "Mac", "St. ", "ter ", "le ", "Abu "]


def last_name(r):
    _, last, _, every = _names()
    name, how = _capital(_pick(r, last, every)), r.random()
    if how < 0.10:
        return r.choice(PARTICLES) + name
    return name + r.choice("- -") + _capital(_pick(r, last, every)) if how < 0.16 else name


def _letters(r, n, pool=string.ascii_uppercase):
    return "".join(r.choice(pool) for _ in range(n))


def code(r):
    """A number of the kind that companies invent for their customers, staff and things."""
    def part():
        how, n = r.random(), r.choice((1, 2, 3, 3, 4, 4, 5, 6, 7, 8))
        if how < 0.6:
            return _letters(r, n, string.digits)
        if how < 0.8:
            return _letters(r, min(n, 5))
        return _letters(r, n, string.digits + r.choice((string.ascii_uppercase, "ABCDEFX", string.ascii_lowercase)))
    parts = [part() for _ in range(r.choice((1, 2, 2, 3, 3, 4)))]
    if r.random() < 0.5:
        parts.insert(0, _letters(r, r.choice((1, 2, 3, 4, 5))))
    value = r.choice(("-", "-", "-", "", "", "/", ".", "_", " ")).join(parts)
    while sum(c.isdigit() for c in value) < 3:
        value += r.choice(string.digits)
    return value[:28]


def same_shape(r, value):
    return "".join(r.choice(string.digits) if c.isdigit() else r.choice(string.ascii_uppercase) if "A" <= c <= "Z"
                   else r.choice(string.ascii_lowercase) if "a" <= c <= "z" else c for c in value)


WORDS = """river stone cloud pixel tiger moon coffee north silver ghost rocket green sunny happy crazy lazy night blue dragon wolf book music
travel garden photo code data game chess bike ocean maple pepper cookie shadow storm magic""".split()


def username(r, first=None, last=None):
    f, n = (re.sub(r"[^a-z]", "", (x or "").lower()) for x in (first or first_name(r), last or last_name(r)))
    f, n = f or "x", n or "y"
    w, sep = r.choice(WORDS), r.choice(("", "", ".", "_", "-"))
    name = r.choice((f[0] + n, f + n[0], f + sep + n, n + sep + f, f[0] + sep + n, f, n + f[0], w + sep + f, f + sep + w, w + sep + r.choice(WORDS), f[:3] + n[:4]))
    if r.random() < 0.45:
        name += r.choice(("", "", "_", ".")) + str(r.choice((r.randint(1, 99), r.randint(1950, 2012), r.randint(100, 9999))))
    return name.title().replace("_", r.choice(("", "_"))) if r.random() < 0.12 else name


LOCALES = ["en_US", "en_GB", "en_CA", "en_AU", "en_IN", "en_IE", "en_NZ", "en_PH", "de_DE", "fr_FR", "fr_CA", "es_ES", "es_MX", "it_IT", "nl_NL", "pt_BR",
           "pt_PT", "pl_PL", "sv_SE", "da_DK", "fi_FI", "no_NO", "cs_CZ", "tr_TR", "ro_RO", "de_CH", "de_AT", "hu_HU", "id_ID"]


@lru_cache(maxsize=None)
def _faker(locale):
    from faker import Faker
    return Faker(locale)


def address(r, short=None):
    """One line: a street alone, or with its town and the rest."""
    f = _faker(r.choice(LOCALES[:8] * 3 + LOCALES))
    f.seed_instance(r.getrandbits(32))
    how = r.random() if short is None else 0.1 if short else 0.9
    if how < 0.35:
        value = f.street_address()
    elif how < 0.45:        # a place with a name and no number
        value = f"{last_name(r)} {r.choice(['House', 'Lodge', 'Farm', 'Cottage', 'Building', 'Court', 'Plaza', 'Ridge', 'Crossing', 'Villas'])}, {f.city()}"
    elif how < 0.6:
        value = f"{r.choice(['Flat', 'Apt.', 'Unit', 'Suite', 'H.No.', 'House No.', 'Plot', 'Room', 'No.'])} {r.randint(1, 999)}{r.choice(['', '', '/' + str(r.randint(1, 40)), r.choice('ABC')])}{r.choice([', ', ' ', ' , '])}{f.street_name()}, {f.city()}"
    elif how < 0.72:
        value = f"{f.street_name()}, {f.city()}" + (", " + f.current_country() if r.random() < 0.3 else "")
    else:
        value = f.address()
    return re.sub(r"\s*\n\s*", r.choice((", ", ", ", ", ", " ")), value)


def _styled(value, old):
    letters = [c for c in old if c.isalpha()]
    return value.upper() if len(letters) > 2 and old.isupper() else value.lower() if letters and old.islower() else value


def varied(text, spans, r):
    """The same text with other values. A value that comes twice is swapped for the same one."""
    new, out, places, at = {}, [], [], 0
    for a, b, label in sorted(spans):
        if a < at:
            continue
        old = text[a:b]
        key = (label, old.lower())
        if key not in new:
            new[key] = (
                first_name(r) if label == "first_name" else last_name(r) if label == "last_name"
                else f"{first_name(r)} {last_name(r)}" if label == "name" else address(r, "," not in old) if label in ("street_address", "address")
                else username(r) if label == "user_name" else code(r) if label in CODES and r.random() < 0.6
                else same_shape(r, old) if label in SAME_SHAPE else old)
        value = _styled(new[key], old) if label in ("first_name", "last_name", "name") else new[key]
        out.append(text[at:a])
        start = sum(map(len, out))
        out.append(value)
        places.append([start, start + len(value), label])
        at = b
    out.append(text[at:])
    return "".join(out), places


def other_case(text, spans, r):
    """Sometimes all in lower case or all in capitals. Letters that would change the length stay."""
    how = r.random()
    if how >= 0.14:
        return text, spans
    change = str.lower if how < 0.09 else str.upper
    return "".join(change(c) if len(change(c)) == 1 else c for c in text), spans


def _fill(template, r):
    """"{P}" a person, "{P1}" the first name of the person before, "{A}" an address and so on."""
    out, spans, people = [], [], []
    names = {"P": "name", "P1": "first_name", "P2": "last_name", "L": "last_name", "F": "first_name", "A": "address", "C": "customer_id", "U": "user_name", "X": "unique_id"}
    for piece in re.split(r"(\{[A-Za-z0-9]+\})", template):
        kind = piece[1:-1] if re.fullmatch(r"\{[A-Za-z0-9]+\}", piece) else None
        if kind is None:
            out.append(piece)
            continue
        if kind in ("P", "L", "F") or not people:
            people.append((first_name(r), last_name(r)))
        first, last = people[-1]
        value = {"P": lambda: " ".join([first, *(first_name(r) for _ in range(r.choice((0, 1, 1)))), last, last_name(r)][:4 if r.random() < 0.3 else 3]) if r.random() < 0.15 else f"{last}, {first}" if r.random() < 0.08 else f"{first} {r.choice(string.ascii_uppercase)}. {last}" if r.random() < 0.08 else f"{first} {last}",
                 "P1": lambda: first, "F": lambda: first, "P2": lambda: last, "L": lambda: last, "A": lambda: address(r), "C": lambda: code(r),
                 "X": lambda: code(r), "U": lambda: username(r, first, last)}.get(kind)
        if value is None:
            out.append(_ordinary(kind, r))
            continue
        value, start = value(), sum(map(len, out))
        out.append(value)
        spans.append([start, start + len(value), names[kind]])
    return "".join(out), spans


THINGS = """report budget invoice meeting schedule contract project server backup printer keyboard manual shipment order delivery sample survey policy
training lesson recipe engine filter valve battery monitor cable chair table window carpet ticket module release branch test build queue
menu kettle lamp folder proposal agenda summary draft chart form parcel bracket pump sensor""".split()
VERBS = "check update review send finish open close replace install order test move clean return approve print record measure".split()
MONTHS = "January February March April May June July August September October November December".split()
TEAMS = """Sales Finance Support Operations Logistics Research Marketing Legal Procurement Engineering Quality Design Payroll Facilities IT HR""".split()
PRODUCTS = ["Oak Desk", "Steel Bracket", "Garden Hose", "Desk Lamp", "Ceramic Mug", "Travel Kettle", "Cordless Drill", "Wool Blanket", "Paper Towels", "USB Cable",
            "Winter Tyre", "Office Chair", "Green Tea", "Running Shoes", "Copper Pipe", "Floor Wax", "Safety Goggles", "Wall Clock"]


def _ordinary(kind, r):
    return {
        "n": lambda: str(r.randint(1, 12)), "nn": lambda: str(r.randint(10, 999)), "N": lambda: str(r.randint(1000, 99999)), "y": lambda: str(r.randint(1950, 2026)),
        "t": lambda: r.choice(THINGS), "T": lambda: r.choice(THINGS).title(), "v": lambda: r.choice(VERBS), "V": lambda: r.choice(VERBS).title(),
        "m": lambda: r.choice(MONTHS), "D": lambda: r.choice(TEAMS), "G": lambda: r.choice(PRODUCTS), "q": lambda: f"{r.randint(1, 900)}.{r.randint(0, 99):02d}",
        "r": lambda: f"{r.randint(0, 9)}.{r.randint(0, 20)}.{r.randint(0, 30)}", "h": lambda: f"{r.getrandbits(r.choice((28, 128, 160, 256))):x}",
        "s": lambda: " ".join(_fill(r.choice(SENTENCES), r)[0] for _ in range(r.choice((1, 1, 2, 3)))), "w": lambda: f"{r.choice(THINGS)}_{r.choice(THINGS)}",
        "e": lambda: r.choice(["Safari", "Firefox", "Chrome", "curl", "Edge", "Windows", "Linux", "Android", "iOS", "Ubuntu"]), "k": lambda: r.choice("ABCDEFGHJKLMNPRSTVWXZ") + str(r.randint(1, 999)),
        "a": lambda: f"{r.choice(THINGS)}{r.choice('-_.')}{r.getrandbits(32):x}.{r.choice(['js', 'css', 'png', 'log', 'zip', 'dat'])}",
        "c": lambda: r.choice(_countries()), "W": lambda: r.choice(CAPITALISED), "S": lambda: r.choice(STANDARDS)(r), "p": lambda: f"{r.randint(0, 100)}%",
        "M": lambda: f"{r.choice(CAPITALISED)}-{r.randint(1, 9)}.{r.randint(0, 9)}-{r.randint(1, 99)}B{r.choice(['', '-it', '-base', '-v2'])}",
    }[kind]()


# Words with a capital letter that are no private names
CAPITALISED = """Monday Tuesday Wednesday Thursday Friday Saturday Sunday Montag Freitag Samstag Lundi Vendredi Lunes Viernes Christmas Easter Ramadan Diwali
Internet Bluetooth Windows Linux Python Excel English French Spanish German Arabic Chinese Japanese Canadian Brazilian Indian European African Asian
Introduction Challenge Insight Application Conclusion Results Method Abstract Appendix Summary Overview Strategy Impact Learning Reflection Reference Figure
Viridis Plasma Rainbow Tensor Struct Enum Union Vector Matrix String Boolean Integer Table Record Parser Widget Canvas Scheduler
Autumn Spring Chairman President Director Captain Nurse Teacher Professor Minister Committee Parliament University College Academy Hospital Museum Library
Renaissance Buddhism Christianity Islam Olympics Jupiter Saturn Atlantic Pacific Himalaya Sahara Amazon Danube Broadway""".split()
STANDARDS = [
    lambda r: f"ISO {r.randint(100, 39999)}:{r.randint(1990, 2026)}", lambda r: f"IEEE Std {r.randint(100, 2999)}.{r.randint(1, 9)}-{r.randint(1985, 2024)}", lambda r: f"RFC {r.randint(700, 9700)}",
    lambda r: f"EN {r.randint(100, 62000)}-{r.randint(1, 9)}", lambda r: f"Form {r.randint(1, 9999)}-{_letters(r, r.randint(1, 4))}", lambda r: f"Form {_letters(r, 1)}-{r.randint(1, 99)}",
    lambda r: f"{_letters(r, 2)}-{r.randint(10, 99)}", lambda r: f"UTF-{r.choice((8, 16, 32))}", lambda r: f"x{r.randint(10, 99)}_{r.choice((32, 64))}", lambda r: f"Article {r.randint(1, 99)}({r.randint(1, 9)})",
    lambda r: f"§ {r.randint(1, 999)}.{r.randint(1, 99)}", lambda r: f"DIN {r.randint(100, 9999)}", lambda r: f"A{r.randint(0, 6)} paper", lambda r: f"IP{r.randint(20, 69)}",
]


@lru_cache(maxsize=1)
def _countries():
    from hush_engine.data import countries_database as c
    found = next(v for k, v in vars(c).items() if k[:2] != "__" and isinstance(v, (set, frozenset, dict, list)) and len(v) > 100)
    return sorted({str(x).title() for x in found if len(str(x)) > 3})


SENTENCES = [
    "The {W} of the {t} is in {c}.", "{W} and {W} are two words for the same {t}.", "People in {c} {v} more than in {c}.", "{c} was the first country to {v} its {t}.", "On {W} we {v} the {t}.",
    "The {W} {T} was built in {y}.", "Parts follow {S} and {S}.", "{S} and {S} are due in {m}.", "I am from {c}, a country that loves the {t}.", "The {W} told us to {v} the {t}.",
    "{c} ({y}) and {c} ({y}) had the largest {t}.", "A {W} {t} is not a {W} {t}.", "Only {p} of the {t} was used, up from {p}.", "The {M} model is smaller than {M}.",
    "Please {v} the {t} before the end of the week.", "The {t} needs a new {t}, which takes about {n} days.", "We {v} every {t} twice and keep the {t} for {n} years.",
    "{D} and {D} agreed on the {t} in {m}.", "The {G} comes in {n} colours and costs {q}.", "See page {nn} of the {t} for the full list.",
    "In {m} {y} the {t} was moved to the second floor.", "Nobody had time to {v} the {t}, so it waits until Monday.", "Section {n}.{n} explains how to {v} a {t}.",
    "Results from {y} and {y} show a small rise of {n} percent.", "The {D} team will {v} the {t} with {D}.", "Version {r} fixes the {t} and removes the old {t}.",
    "If the {t} is empty, {v} it and start again.", "Most of the {t} was written in {y}.", "I think the {t} is fine, but the {t} could be shorter.",
    "Studies of COVID-19, H1N1 and H5N1 are listed in table {n}.", "The Canadian and German versions of the {t} differ.", "Room {nn} is free from {n} until {n}.",
    "Chapter {n} describes the {t}; figure {n} shows each {t} in detail.", "A {t} of this size weighs {nn} grams and holds {n} litres.",
    "The Board approved the {T} Policy.", "Our {T} {T} starts at the beginning of {m}.", "No {t} was lost, and the {t} arrived on time.",
]
CLEAN = [
    "{W}\n\n{s}\n\n{W}\n\n{s} {s}", "{W}: {s}\n{W}: {s}", "GET /assets/{a} HTTP/1.1 304 0\nGET /{t}/{a} HTTP/1.1 200 {N}\n", "Filesystem  Blocks  Used  Available  Capacity\n/{t}  {N}  {N}  {N}  {p}\n/{t}  {N}  {N}  {N}  {p}\n",
    "from {t} import {W}, {W}\n\ndef {w}(x: {t}.{W} | None) -> tuple[{t}.{W}, {t}.{W}]:\n    return {t}.{t}{n}, {t}.float{nn}\n", "colors = [\"{W}\", \"{W}\", \"{W}\"]\nname = \"{W}\"\n{t}{n}v, {t}{n}c = {w}(x, {n})\n",
    "     -{k}, --{t}-{t}\n             {V} the {t}. The default is {nn}.\n\n     --no-{t}\n             {s}\n", "Country,Capital region,Share\n{c},{W},{p}\n{c},{W},{p}\n{c},{W},{p}\n", "margin: 0px -{n}em {n}px #CCC; width: {p};",
    "1. {W}\n2. {W}\n3. {W}\n\n{s}", "{s} {s} {s} {s} {s} {s}", "hf download {t}/{M} --max {nn}\nimage: {t}/{t}:{r}\n", "Le {n}\n\n{n}e étage\n\n{W}, {n}. {m} {y}\n\n{s}",
    "{s}\n\n{s}\n\n{s}", "{s} {s} {s} {s}", "# {T} {T}\n\n{s}\n\n## {V} the {t}\n\n1. {V} the {t}.\n2. {V} the {t} ({nn} mm).\n3. {V} part {k}.\n",
    "References\n[{n}] Journal of {T} Studies, {y}, vol. {n}, pp. {nn}-{nn}.\n[{n}] {T} Review, {y}, p. {nn}.", "The idea is older (ibid., {y}, p.{nn}) and was revised in {y} (see also {y}, pp. {nn}-{nn}).",
    "def {w}({t}, {t}2):\n    \"\"\"{V} the {t}.\"\"\"\n    {t} = {w}[{nn}]\n    assert {t}.shape == ({nn}, {n})\n    return {t} + {q}\n",
    "import os\n\napi_key = os.environ[\"{w}\"]\nclient = connect(api_key=api_key, timeout={nn})\n", "Set `api_key`, `password` and `token` in the settings file. The default timeout is {nn}.",
    "assert x.shape[0] == {nn}\nassert y.size == {N}\nfor i in range({nn}):\n    {w}(i)\n", "const {t}{T} = ({t}) => { return {t}.{t}Count > {nn}; };\n", "SELECT {w}, {t}_id, {t}_name FROM {w} WHERE {t}_id = ? LIMIT {nn};",
    "{y}-03-{nn} INFO {w} started agent={e} status=200 time={nn}ms\n{y}-03-{nn} WARN {w} retry={n} agent={e} queue={t}\n", "GET /{t}/{w} HTTP/1.1 200 {N} agent={e}\nGET /{t}.css 304 agent={e}\n",
    "commit {h}\n    {V} the {t} in {w}\n\nsha256: {h}  {t}-{r}.tar.gz\n", "{t}=={r}\n{w}>={r}\n{t}-{t}=={r}\n",
    "| Item | Qty | Price |\n| --- | --- | --- |\n| {G} | {n} | {q} |\n| {G} | {n} | {q} |\n| {G} | {n} | {q} |\nTotal {q}", "Item,Quantity,Unit price\n{G},{n},{q}\n{G},{n},{q}\n{G},{n},{q}\n",
    "Packing list\n{n} x {G}\n{n} x {G}\n{n} x {G}\nWeight: {nn} kg\nCarton size: {nn} x {nn} x {nn} cm\n", "Product: {G}\nColour: Green\nModel: {k}\nPower: {nn} W\nIn stock: Yes\nWarranty: {n} years\n",
    "{n}. Term. This Agreement starts on the first day of {m} {y} and ends after {n} years.\n{n}. Payment. The Client pays the Provider within {nn} days of the invoice.\n{n}. Notices. Each Party sends notices in writing.",
    "The Buyer and the Seller agree that the Goods are delivered as described in Schedule {n}. {s}", "[10:{nn}] hey did you {v} the {t}?\n[10:{nn}] yes, done. want me to {v} the {t} too?\n[10:{nn}] no thanks, {D} does that\n",
    "customer: hi, my {t} stopped working\nagent: sorry to hear that. did you {v} it?\ncustomer: yes, twice\nagent: then we will replace the {t}\n", "Agenda\n1. {T} {t}\n2. {D} update\n3. {V} the {t}\n4. Any other business\n",
    "Name:\nAddress:\nDate of birth:\nCustomer number:\nSignature:\n\n{s}", "First name | Last name | Employee ID | Department\n--- | --- | --- | ---\n(to be filled in)\n\n{s}", "{D}\t{nn}\t{nn}\t{q}\n{D}\t{nn}\t{nn}\t{q}\n{D}\t{nn}\t{nn}\t{q}\nTotal\t{N}\t{N}\t{q}\n",
    "Warning {k}: the {t} is too hot. {V} the {t} and wait {nn} minutes.\nError {nn}: {t} not found.\n", "Ingredients\n{nn} g flour\n{nn} g butter\n{n} eggs\n{n} tsp salt\n\nMix the flour and butter. Bake for {nn} minutes at 180 degrees.",
    "{T} Inc. and the {T} Group opened an office in {m}. {s}", "{\n  \"{w}\": {nn},\n  \"{t}_enabled\": true,\n  \"{t}\": \"{t}\",\n  \"version\": \"{r}\"\n}\n", "<{t}>\n  <{t}_count>{nn}</{t}_count>\n  <status>{t}</status>\n</{t}>\n",
    "Goals for {y}-{y}: {V} the {t}, {V} the {t} and grow {D} by {n} percent.", "Sales, IT, HR and Legal each {v} one {t}. {s}", "Q{n} {y}: {D} {nn}, {D} {nn}, {D} {nn}. {s}",
]
PEOPLE = [
    "- {P}\n- {P}\n- {P}\n", "{F} called.\n{F}: see {C}", "Support agent {F} answered. {s}", "Surgeon: dr. {L}\nDate: {n} {m} {y}\n{s}", "Guest: {P}\nBooked by: {P}\nRoom {nn}", "| {P} | {nn} |\n| {P} | {nn} |\n| {F} | {nn} |\n",
    "I, {P}, born {n} {m} {y}, confirm that {s}", "To: {P} ({C})\nFrom: {U}\n", "contact {U} at the {D} desk", "Prepared by {U} for {P}.", "sent from {A} to {A}", "{s}\n\n-- \n{P}\n{A}", "{P} and {F} {L} were there. {P1} left early.",
    "{P}\n{s}", "{s} {P} said so. {s} {P1} agrees.", "{s} According to {P}, the {t} is ready. {P2} will {v} it.", "Hi {F},\n\n{s}\n\nThanks,\n{P}", "dear {F}, {s} best, {F}", "Hello {P},\n{s}\n\n{P}\n{D} Manager",
    "{U}: did you {v} the {t}?\n{U}: yes\n{U}: ask {F} about it\n", "[10:{nn}] {F}: {s}\n[10:{nn}] {F}: ok thanks {F}\n", "{P}: {s}\n{P}: {s}\n", "Present: {P}, {P}, {P} and {P}\nApologies: {P}\n{s} {F} takes notes.",
    "Name | Department | Employee ID\n--- | --- | ---\n{P} | {D} | {C}\n{P} | {D} | {C}\n{P} | {D} | {C}\n", "first,last,id,city\n{F},{L},{C},\n{F},{L},{C},\n{F},{L},{C},\n", "{P}\t{C}\t{D}\n{P}\t{C}\t{D}\n{P}\t{C}\t{D}\n",
    "Customer {C} called about the {G}. {s}", "Your order {C} has left our {t}. {s}", "Refund for {C}: {q}. Approved by {P}.", "{C}, {C} and {C} are on hold until {D} can {v} them.", "Re: {C}\n\n{s}", "**{C}**\n{s}",
    "Case {C} ({P}): {s}", "Passport {X}, issued to {P}. {s}", "passport no {X}\n{s}", "{P} (passport {X}) and {P} (passport {X}) travel in {m}.", "Traveller: {P}\nDocument: {X}\n",
    "{P} lives at {A}. {s}", "Please send the {G} to {A}.", "Ship to:\n{P}\n{A}\n\n{s}", "We met at {A} to {v} the {t}.", "Office: {A}\nHome: {A}\n", "The property at {A} was inspected in {m}. {P1} owns it.",
    "Visit {A} or write to {P}, {A}.", "Workplace: {A}. Contact {P}, ext. {nn}.", "{C},{P},{A},{q}\n{C},{P},{A},{q}\n", "follow me @{U} for more", "Instagram: {U}, Twitter: @{U}", "posted by {U} in {m} {y}\n{s}",
    "{U} and {U} pushed to {w}", "user={U} action={t} id={C} agent={e}", "{y}-02-{nn} login {U} ok\n{y}-02-{nn} logout {U}\n", "The {t} is assigned to {U}; {U} reviews it.", "Report written by {U}. {s}",
    "Signed by {P} and witnessed by {P}.", "{P} v. {P}\n\n{s} Mr {P2} denies this. Ms {L} and Dr. {L} were present.", "Patient {P} was seen by Dr. {L}. {P1} feels better.", "{L}, {F}\n{L}, {F}\n{L}, {F}\n", "{s} Ask {F} or {F}.",
    "My name is {P} and my number is {C}.", "i spoke to {P} yesterday. {P1} told me that {t} is late", "cc: {P}; {P}; {P}", "From: {P}\nTo: {P}\nSubject: {T} {t}\n\n{F},\n{s}\n{F}", "{\"name\": \"{P}\", \"id\": \"{C}\", \"user\": \"{U}\"}",
    "<person><first>{F}</first><last>{L}</last><ref>{C}</ref></person>", "{P}'s {t} and {F}'s {t} were swapped. {s}", "Photo: {P}. Text: {P}", "Congratulations to {P}, {P} and {P} on the {t}!", "{P}, {D}: \"{s}\"",
]


def people(r):
    text, spans = _fill(r.choice(PEOPLE), r)
    if r.random() < 0.5:
        more, rest = _fill(r.choice(PEOPLE), r)
        spans = spans + [[a + len(text) + 2, b + len(text) + 2, k] for a, b, k in rest]
        text = text + "\n\n" + more
    return text, spans


@lru_cache(maxsize=1)
def _manuals():
    """Python's own manual texts and code, from the computer this runs on, without lines that name an author."""
    folder, out = Path(sysconfig.get_paths()["stdlib"]), []
    for path in sorted(folder.glob("*.py")) + sorted(folder.glob("[a-z]*/*.py")):
        if "test" in path.parts or "site-packages" in path.parts:
            continue
        try:
            source = path.read_text(encoding="utf-8")
            texts = [ast.get_docstring(n) or "" for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))]
        except (UnicodeDecodeError, SyntaxError):
            continue
        lines = source.split("\n")
        texts += ["\n".join(lines[i:i + 40]) for i in range(0, len(lines), 200)]
        for t in texts:
            t = "\n".join(x for x in t.split("\n") if not re.search(r"@\w|author|copyright|written|contribut|\bby [A-Z]|thanks|[A-Z][a-z]+ [A-Z][a-z]+", x, re.IGNORECASE if "@" in x else 0))
            if len(t) > 150:
                out.append(t[:3000])
    return out


def clean(r):
    if r.random() < 0.35 and _manuals():
        return r.choice(_manuals()), []
    return _fill(r.choice(CLEAN), r)[0], []


AS_WORDS = {"first_name": 0.4, "last_name": 0.8}     # so many of the names become ordinary words in `with_word_names`


def _word_names(text, spans, r):
    """The same text, where most last names and some first names are ordinary words."""
    out, at, new, moved = "", 0, {}, []
    for a, b, label in sorted(map(tuple, spans)):
        if a < at:
            continue
        value = text[a:b]
        if label in AS_WORDS and value.isalpha():
            name = new.setdefault((label, value.lower()), r.choice(_common_words()).capitalize() if r.random() < AS_WORDS[label] else value)
            value = name.upper() if value.isupper() and b - a > 1 else name.lower() if value.islower() else name
        out += text[at:a]
        moved.append([len(out), len(out) + len(value), label])
        out, at = out + value, b
    return out + text[at:], moved


@lru_cache(maxsize=1)
def _common_words():
    lines = (Path(hush_engine.__file__).parent / "data" / "common_words.txt").read_text(encoding="utf-8").split()
    return [w for w in lines if w.isalpha() and 3 <= len(w) <= 10]


def with_word_names(lines, seed, count=4500):
    """`count` documents with such names, and a text about invented people after every third."""
    r = random.Random(seed)
    lines = r.sample(lines, len(lines))
    for line in lines:
        d = json.loads(line)
        if count and any(label in AS_WORDS for *_, label in d["spans"]):
            count -= 1
            texts = [(d["text"], d["spans"])] + ([people(r)] if count % 3 == 0 else [])
            yield from (json.dumps(dict(zip(("text", "spans"), _word_names(*x, r)))) for x in texts)
