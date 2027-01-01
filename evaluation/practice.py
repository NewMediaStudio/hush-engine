"""Practice documents for what the other sets are too easy to show.

    python -m evaluation --split addresses | address-mix | numbers | rare-names

Written by hand for this purpose: street, town and person names that no list
knows, and numbers whose label is the only clue. Street and town names are put
together from syllables, so a word list cannot help. Tune on these freely. Each
split has a second half (`--split addresses-check`) with other templates and
other values: look at its scores, not at its misses.
"""

import random
import re
import string
from typing import List

from .documents import Document

_START = "Bra Cal Dor El Fen Gar Hol Kes Lan Mor Nor Pel Quin Ros Sel Tar Ul Ven Wex Yar Zel Bri Cor Dun Fal Ost".split()
_MIDDLE = "ba den do fi ga lo mi na ra si ta ve wi".split()
_END = "ck dale den ford gren lin mont ner rick sby son stad ton vell wick worth x".split()
_SUFFIXES = {
    "tune": "Street St Avenue Ave Road Rd. Drive Lane Court Blvd Extensions Knolls Shoals Ridge Point Crossing Fords Via Loop Pike "
            "Junctions Mews Spur Trafficway Hollow Isle Cove Track Walks Landing Manor Heights Run Pass".split(),
    "check": "Street Road Ave. Dr. Ln Ct. Boulevard Village Springs Meadows Gateway Ferry Harbors Stream Brook Island Mission Ways Turnpike "
             "Plain Views Forge Course Rapids Station Vista Glens Motorway Keys Bend Parkway Union".split(),
}
_STATES = "AL AZ CA CO FL GA IA ID IL IN KY LA MA ME MI MN MO MS NC ND NE NH NJ NM NV NY OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY".split()
_LONG_STATES = ["Montana", "New Hampshire", "Ohio", "West Virginia", "Oregon", "South Dakota"]


class _Maker:
    def __init__(self, half: str, rng: random.Random):
        self.half, self.r = half, rng

    def word(self) -> str:
        r = self.r
        return r.choice(_START) + (r.choice(_MIDDLE) if r.random() < 0.5 else "") + r.choice(_END)

    def digits(self, n: int) -> str:
        return "".join(self.r.choices(string.digits, k=n))

    def letters(self, n: int) -> str:
        return "".join(self.r.choices("ABCDEFGHJKLMNPRSTUVWXYZ", k=n))

    def mix(self, n: int, pool: str = string.ascii_letters + string.digits) -> str:
        while True:
            v = "".join(self.r.choices(pool, k=n))
            if any(c.isdigit() for c in v) and any(c.isalpha() for c in v):
                return v

    # Places
    def number(self) -> str:
        return str(self.r.choice([self.r.randint(2, 99), self.r.randint(100, 999), self.r.randint(1000, 99999)]))

    def city(self) -> str:
        w = self.word()
        return self.r.choice([w, w, f"New {w}", f"Port {w}", f"{w}ville", f"Lake {w}", f"North {w}", f"{w}-on-Sea", f"St. {w}"])

    def street(self) -> str:
        r = self.r
        name = r.choice([self.word(), self.word(), f"{self.word()} {self.word()}", f"{r.choice(['N', 'S', 'West', 'E.'])} {self.word()}",
                         f"{r.randint(2, 120)}th", "Silver Birch", "Old Mill"])
        return f"{self.number()} {name} {r.choice(_SUFFIXES[self.half])}"

    def unit(self) -> str:
        return self.r.choice([f"Apt. {self.digits(3)}", f"Suite {self.digits(3)}", f"Unit {self.r.randint(1, 40)}{self.letters(1)}", f"#{self.digits(2)}",
                              f"Apt {self.r.randint(1, 30)}", f"Floor {self.r.randint(2, 30)}"])

    def zip(self) -> str:
        return self.digits(5) + (f"-{self.digits(4)}" if self.r.random() < 0.2 else "")

    def STREET(self) -> str:
        return self.street() + (self.r.choice([" ", ", "]) + self.unit() if self.r.random() < 0.4 else "")

    def US(self) -> str:
        r = self.r
        region = r.choice(_STATES) if r.random() < 0.8 else r.choice(_LONG_STATES)
        return f"{self.STREET()}, {self.city()}, {region} {self.zip()}" + (r.choice([", USA", ", United States"]) if r.random() < 0.15 else "")

    def US_LINES(self) -> str:
        return f"{self.STREET()}\n{self.city()}, {self.r.choice(_STATES)} {self.zip()}"

    def NO_ZIP(self) -> str:
        return f"{self.STREET()}, {self.city()}, {self.r.choice(_STATES)}"

    def STREET_CITY(self) -> str:
        return f"{self.STREET()}, {self.city()}"

    def UK(self) -> str:
        r = self.r
        flat = r.choice(["", "", f"Flat {r.randint(1, 60)}, ", f"Studio {r.randint(10, 99)}\n" if self.half == "tune" else "Flat 2B\n"])
        road = f"{r.randint(1, 200)} {self.word()} {r.choice(['Road', 'Lane', 'Close', 'Gardens', 'Green', 'Rise', 'Row', 'Hill', 'Walk'])}"
        code = f"{self.letters(r.choice([1, 2]))}{r.randint(1, 20)} {r.randint(1, 9)}{self.letters(2)}"
        return f"{flat}{road}, {self.city()}, {code}" if r.random() < 0.6 else f"{flat}{road}\n{self.city()}\n{code}"

    def CANADA(self) -> str:
        code = f"{self.letters(1)}{self.digits(1)}{self.letters(1)} {self.digits(1)}{self.letters(1)}{self.digits(1)}"
        return f"{self.STREET()}, {self.city()}, {self.r.choice(['ON', 'BC', 'QC', 'AB', 'NS'])} {code}"

    def EUROPE(self) -> str:
        r, w, n = self.r, self.word(), str(self.r.randint(1, 240))
        forms = {
            "tune": [f"{w}straße {n}, {self.digits(5)} {self.word()}", f"{n} rue de {w}, {self.digits(5)} {self.word()}",
                     f"Calle {w} {n}, {self.digits(5)} {self.word()}", f"Via {w} {n}, {self.digits(5)} {self.word()}",
                     f"{w}straat {n}, {self.digits(4)} {self.letters(2)} {self.word()}"],
            "check": [f"{w}weg {n}a, {self.digits(5)} {self.word()}", f"{n}, avenue du {w}, {self.digits(5)} {self.word()}",
                      f"Avenida {w} {n}, {self.digits(5)} {self.word()}", f"Piazza {w} {n}, {self.digits(5)} {self.word()}",
                      f"{w}gatan {n}, {self.digits(3)} {self.digits(2)} {self.word()}", f"Rua {w} {n}, {self.digits(4)}-{self.digits(3)} {self.word()}"],
        }
        return r.choice(forms[self.half])

    # Numbers known by their label
    def _id(self, *prefixes: str) -> str:
        r, p = self.r, self.r.choice(prefixes)
        return r.choice([f"{p}-{self.digits(6)}", f"{p}{self.digits(5)}", self.digits(r.randint(5, 9)), f"{p}-20{r.randint(10, 25)}-{self.digits(4)}",
                         f"{self.letters(2)}{self.digits(4)}{self.letters(2)}", self.mix(8, string.ascii_lowercase + string.digits),
                         f"{self.letters(3)}-{self.digits(3)}-{self.digits(4)}", f"{self.digits(3)}-{self.letters(2)}-{self.digits(3)}"])

    def CUSTOMER_ID(self) -> str:
        return self._id("CUST", "C", "CU", "ACC")

    def EMPLOYEE_ID(self) -> str:
        return self._id("EMP", "E", "HR")

    def CERTIFICATE(self) -> str:
        r = self.r
        return r.choice([self._id("CERT", "LIC", "RN"), f"{self.letters(2)}/{self.digits(4)}/{self.digits(5)}", f"{self.letters(3)} {self.digits(3)} {self.digits(4)}",
                         f"{self.letters(1)}{self.digits(2)}.{self.digits(5)}"])

    def PLATE(self) -> str:
        r = self.r
        return r.choice([f"{self.letters(3)}-{self.digits(4)}", f"{self.letters(3)} {self.digits(3)}", f"{self.digits(1)}{self.letters(3)}{self.digits(3)}",
                         f"{self.letters(2)}{self.digits(2)} {self.letters(3)}", f"{self.digits(3)} {self.letters(3)}", f"{self.letters(1)}-{self.letters(2)} {self.digits(4)}",
                         f"{self.digits(2)}-{self.letters(2)}-{self.digits(2)}", f"{self.digits(3)}-{self.letters(2)}{self.digits(1)}"])

    def DEVICE(self) -> str:
        r, h = self.r, "0123456789abcdef"
        return r.choice([self.digits(15), ":".join(self.mix(2, h).upper() for _ in range(6)), f"SN-{self.mix(10).upper()}", self.mix(12).upper(),
                         "-".join(self.mix(n, h) for n in (8, 4, 4, 4, 12)), self.mix(16, h), f"{self.letters(2)}-{self.digits(4)}-{self.mix(4).upper()}",
                         f"{self.digits(2)}-{self.digits(6)}-{self.digits(6)}-{self.digits(1)}"])

    def TOKEN(self) -> str:
        r = self.r
        return r.choice([self.mix(32), self.mix(20), f"{r.choice(['tok', 'ak', 'app', 'prod'])}_{self.mix(24)}", self.mix(40, string.ascii_lowercase + string.digits),
                         f"{self.mix(12)}-{self.mix(12)}", f"{self.mix(18)}+{self.mix(9)}/{self.mix(8)}=="])

    def PASSWORD(self) -> str:
        r = self.r
        return r.choice([self.mix(8) + r.choice("!$#%*"), f"{self.word()}{self.digits(3)}!", f"{self.mix(4)}@{self.mix(5)}", self.mix(10), f"{self.word()}_{self.digits(4)}",
                         f"{r.choice('^&(')}{self.mix(7)}{r.choice(')+*')}"])

    def CARD(self) -> str:      # any digits: no check digit
        first = self.r.choice("3456")
        if first == "3":
            return self.r.choice([f"34{self.digits(13)}", f"37{self.digits(2)} {self.digits(6)} {self.digits(5)}"])
        d = first + self.digits(15)
        return self.r.choice(["", " ", "-"]).join(d[i:i + 4] for i in range(0, 16, 4))

    def NATIONAL(self) -> str:
        r = self.r
        return r.choice([f"{r.randint(900, 999)}-{self.digits(2)}-{self.digits(4)}", self.digits(9), f"000-{self.digits(2)}-{self.digits(4)}",
                         f"TN {self.digits(2)} {self.digits(2)} {self.digits(2)} F", f"TN{self.digits(6)}M", f"{self.digits(2)}{self.letters(1)}{self.digits(5)}",
                         f"{self.letters(2)} {self.digits(2)} {self.digits(2)} {self.digits(2)} {self.letters(1)}"])


_T = {
    ("addresses", "tune"): [
        "The courier left the parcel at {US} by mistake.", "Address: {US}\nPhone: on file", "She has lived at {STREET} for eleven years.",
        "Ship to:\n{US_LINES}\n\nThank you for shopping with us.", "The meeting point is {NO_ZIP}, next to the bakery.", '{{"address": "{US}", "active": true}}',
        "Water damage was reported at {STREET_CITY} on the ground floor.", "id\tname\taddress\n1\tfirst\t{US}\n2\tsecond\t{US}", "Please update our records: {UK}.",
        "Property address: {UK}\nRent is due monthly.", "Our new office is at {CANADA}. The old one has closed.", "Rechnungsadresse: {EUROPE}",
        "Her parents still live at {EUROPE}, close to the station.", "street_address: {STREET}\nstatus: verified", "Service visit planned for {STREET}. Bring the long ladder.",
        "<address>{US}</address>", "Return the form to {STREET} before noon.", "Previous residence was {US} and before that {US}.",
        "The witness walked from {STREET} to the bus stop.", "Billing address\n{STREET}\n{US_LINES}",
    ],
    ("addresses", "check"): [
        "Deliver the piano to {US} after four o'clock.", "Home address - {US}", "The fire started in a kitchen at {STREET}.", "Tenant moved out of {STREET_CITY} in spring.",
        "Mailing label\n{US_LINES}", "delivery_address = '{US}'", "customer,address,total\nA1,\"{US}\",12.50\nA2,\"{US}\",8.10", "Our branch on {STREET} is closed today.",
        "Correspondence should go to {UK}", "The van was parked outside {UK} all night.", "Registered office: {CANADA}", "Moved to {EUROPE} last autumn.",
        "Adresse : {EUROPE}", "He gave his address as {NO_ZIP} when he was stopped.", "Pick-up: {STREET}\nDrop-off: {STREET}", "| Site | {US} |\n| Manager | absent |",
    ],
    ("numbers", "tune"): [
        "Customer ID: {CUSTOMER_ID}\nPlan: basic", "The refund for customer ID {CUSTOMER_ID} was issued.", '{{"customer_id": "{CUSTOMER_ID}", "tier": 2}}',
        "customer_id,plan\n{CUSTOMER_ID},basic\n{CUSTOMER_ID},plus", "Employee {EMPLOYEE_ID} clocked in late.", "Employee ID: {EMPLOYEE_ID}", "Badge issued to employee number {EMPLOYEE_ID}.",
        "employeeId={EMPLOYEE_ID}", "Certificate number {CERTIFICATE} expires in June.", "Nursing license: {CERTIFICATE}", "license_number\tstate\n{CERTIFICATE}\tactive",
        "He holds permit no. {CERTIFICATE} for the crane.", "The car with license plate {PLATE} blocked the gate.", "Licence plate: {PLATE}", "Vehicle registration {PLATE}, blue estate car.",
        "license_plate: {PLATE}\ncolour: grey", "A van, plates {PLATE}, was towed.", "Device ID: {DEVICE}", "Serial number {DEVICE} is out of warranty.", '"device_identifier": "{DEVICE}"',
        "MAC address {DEVICE}", "Set api_key to {TOKEN} in the config file.", "API key: {TOKEN}", "Authorization: Bearer {TOKEN}", 'access_token = "{TOKEN}"', "The secret key is {TOKEN}.",
        "Password: {PASSWORD}", "Your temporary password is {PASSWORD}. Change it at first login.", "login with password {PASSWORD} and restart", '"password": "{PASSWORD}"',
        "Card number: {CARD}", "Charged to credit card {CARD} yesterday.", "credit_card_number\tamount\n{CARD}\t14.20", "SSN: {NATIONAL}", "National insurance number {NATIONAL} was checked.",
        "national_id: {NATIONAL}", "Account ID {CUSTOMER_ID}, employee ID {EMPLOYEE_ID}, plate {PLATE}.",
    ],
    ("numbers", "check"): [
        "Client number {CUSTOMER_ID} has two open tickets.", "customer-id | since\n{CUSTOMER_ID} | spring\n{CUSTOMER_ID} | summer", "Customer reference: {CUSTOMER_ID}", "<customerId>{CUSTOMER_ID}</customerId>",
        "Staff ID {EMPLOYEE_ID} approved the leave.", "Personnel number: {EMPLOYEE_ID}", "Certification ID: {CERTIFICATE}", "Her medical licence number is {CERTIFICATE}.", "certificate_license_number={CERTIFICATE}",
        "Registration plate {PLATE} was filmed twice.", "Plate number: {PLATE}", "vehicle,license_plate\nvan,{PLATE}\ncar,{PLATE}", "The tracker (device identifier {DEVICE}) is offline.", "Device serial: {DEVICE}",
        "IMEI or serial no.: {DEVICE}", "export SERVICE_TOKEN={TOKEN}", "client secret: {TOKEN}", "Use the token '{TOKEN}' for staging.", "pwd={PASSWORD}", "The password for the archive is \"{PASSWORD}\".", "passcode: {PASSWORD}",
        "Debit card {CARD} was reported stolen.", "Payment card no. {CARD}", "Social security number is {NATIONAL}.", "NINO: {NATIONAL}", "| SSN | {NATIONAL} |",
    ],
}

# Unlisted names: Faker locales that hush_engine/data/popular_names was not built from
_RARE = {
    "tune": [
        "Yesterday {N} asked whether the parking permit could be renewed.", "The gym cancelled the membership of {N} after two missed payments.", "I spoke to {N} at the front desk and she promised a refund.",
        "Our plumber, {N}, charged for three hours of work.", "Please give the parcel to {F} when he comes back from lunch.", "{F} is allergic to penicillin and should not be given amoxicillin.",
        "According to {N}, the roof was already leaking in the spring.", "Hello {F},\n\nThe dentist can see you on Monday at nine.\n\nBest,\n{F}", "Mr. and Mrs. {L} arrived late and asked for a quiet room.",
        "{N}'s lease ends in August, and he wants to stay another year.", "I told {F}'s teacher that he would be absent on Friday.", "Attendees\n{N}\n{N}\n{N}",
        "Name\tRole\tExtension\n{N}\tNight nurse\t114\n{N}\tPorter\t208", "{N}\nThe Lighthouse Restaurant and what it taught me about service\n\nWhen I started working there I was nineteen.",
        "{L}, {F}\n{L}, {F}\n{L}, {F}", "Sent from my phone\n\n{N}\nSales assistant", "On behalf of the {L} family, we thank you for your kind words.", "Ask {F} about the invoice, she keeps the receipts.",
        "The baby, {N}, was born at 4.12 in the morning and weighs 3.4 kg.", "After the accident {N} drove himself to the hospital.",
    ],
    "check": [
        "The locksmith told {N} to change the cylinder.", "{N} and her sister inherited the house.", "Nobody has seen {F} since the storm.", "The {L} household has not paid the water bill.",
        "Shift swap: {N} takes over from {N}.", "Coach's report\n\n{F} trained hard and {F} sprained an ankle.", "Condolences to {N}'s widow.", "{F} {L} (cello)\n{F} {L} (viola)", "My cousin {F} works nights at the bakery.",
        "Seat 14C is taken by {N}, who asked for a vegetarian meal.", "Prescribed for Mrs. {L}: two tablets a day.", "Yours truly,\n\n{N}", "Did {N} ever return the drill?", "{N} was promoted while {F} was on leave.",
    ],
}


def generated(split: str, per_template: int = 12) -> List[Document]:
    kind, half = (split[:-6], "check") if split.endswith("-check") else (split, "tune")
    if kind == "address-mix":
        return _mixed(half, 40 * per_template)
    templates = _RARE[half] if kind == "rare-names" else _T[kind, half]
    names = _unlisted_names(half) if kind == "rare-names" else {}
    docs = []
    for t, template in enumerate(templates):
        rng = random.Random(f"{split}/{t}")
        make = _Maker(half, rng)
        for i in range(per_template):
            text, spans, at = "", [], 0
            for m in re.finditer(r"\{\{|\}\}|\{([A-Z_]+)\}", template):
                text += template[at:m.start()]
                at = m.end()
                if not m[1]:
                    text += m.group()[0]
                    continue
                if names:
                    first, last = rng.choice(names["first"]), rng.choice(names["last"])
                    value, label = {"N": f"{first} {last}", "F": first, "L": last}[m[1]], "PERSON"
                else:
                    value, label = getattr(make, m[1])(), m[1]
                spans.append((len(text), len(text) + len(value), label))
                text += value
            docs.append(Document(f"{'check-' * (half == 'check')}{kind}-{t}-{i}", text + template[at:], spans, f"{split}-{t}", [kind]))
    return docs


def _unlisted_names(half: str) -> dict:
    import importlib

    from hush_engine.data.names_database import get_names_database
    known = get_names_database()
    out = {}
    for kind in ("first", "last"):
        found = set()
        for locale in ("de_LI", "de_LU", "en", "en_GB", "en_IE", "en_NZ", "en_TH", "uz_UZ"):
            provider = importlib.import_module(f"faker.providers.person.{locale}").Provider
            for attribute in (f"{kind}_names", f"{kind}_names_male", f"{kind}_names_female"):
                found.update(str(n) for n in getattr(provider, attribute, ()) or ())
        found = sorted(n for n in found if re.fullmatch(r"[A-Z][a-z]{2,}", n) and not known.is_name(n))
        out[kind] = found[half == "check"::2]
    return out


# Every pair of conditions, not every combination: kind of street, flat, town, what stands before and after, way of writing
_MIX = {
    "tune": {
        "before": ["Address: ", "Home address - ", '"street": "', "She lives at ", "Sent it to ", "", "Patient: M. Osterlund, ", "Tel 212-555-0143, ", "the parcel for ", "Location\t"],
        "after": ["", ".", ", and the bell is broken", " since last winter", "\nPhone: 212-555-0188", '", "zip": null', " (rear entrance)", "; call first", " and 2 other places", "\tyes"],
    },
    "check": {
        "before": ["Residence: ", "Deliver to: ", "addr=", "He was found near ", "Works from ", "- ", "Order 88120, ", "maria@example.com, ", "the flat above ", "| Home | "],
        "after": ["", "!", " but nobody opened", ", where the fire began", "\nEmail: maria@example.com", " | none", " [verified]", ": two rooms", ", DOB 03/14/1985", "\n\nRegards"],
    },
}


def _mixed(half: str, count: int) -> List[Document]:
    docs = []
    for i in range(count):
        r = random.Random(f"mix/{half}/{i}")
        make, name = _Maker(half, r), r.choice
        streets = [lambda: f"{make.number()} {make.word()} {name(_SUFFIXES[half])}", lambda: f"{make.number()} {make.word()} {make.word()} {name(_SUFFIXES[half])}",
                   lambda: f"{make.number()} {r.randint(11, 180)}th {name(['Street', 'Ave', 'St', 'Road'])}", lambda: f"{make.number()} {name(['N', 'SW', 'East', 'S.'])} {make.word()} {name(_SUFFIXES[half])}",
                   lambda: f"{make.number()} {make.word()} {name(_SUFFIXES[half])}", lambda: f"{make.number()} O'{make.word()} {name(_SUFFIXES[half])}", lambda: f"{make.number()}-{r.randint(1, 99)} {make.word()} {name(_SUFFIXES[half])}",
                   lambda: make.EUROPE()]
        towns = [lambda: "", lambda: f", {make.city()}", lambda: f", {make.city()}, {name(_STATES)}", lambda: f", {make.city()}, {name(_STATES)} {make.zip()}", lambda: f"\n{make.city()}, {name(_STATES)} {make.zip()}",
                 lambda: f" {make.city()} {name(_STATES)} {make.zip()}", lambda: f", {make.city()} {make.zip()}", lambda: f", {make.city()}, {name(_LONG_STATES)}, {make.zip()}, USA"]
        s = i % len(streets)
        value = streets[s]()
        if s != len(streets) - 1:       # the European ones are whole
            value += name(["", "", f" {make.unit()}", f", {make.unit()}"]) + name(towns)()
        style = name(["plain", "plain", "plain", "plain", "lower", "upper", "no commas"])
        if style == "no commas":
            value = value.replace(",", "")
        before, after = name(_MIX[half]["before"]), name(_MIX[half]["after"])
        change = {"lower": str.lower, "upper": lambda t: "".join(c.upper() if len(c.upper()) == 1 else c for c in t)}.get(style, str)
        before, value, after = change(before), change(value), change(after)
        docs.append(Document(f"{'check-' * (half == 'check')}mix-{i}", before + value + after, [(len(before), len(before) + len(value), style.upper())], f"mix-{half}-{i}", ["mix"]))
    return docs


PRACTICE = [f"{kind}{half}" for kind in ("addresses", "address-mix", "numbers", "rare-names") for half in ("", "-check")]
