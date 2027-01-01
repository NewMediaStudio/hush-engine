"""Harder practice documents for addresses, whole and in parts.

    python -m evaluation --split places          tune on these
    python -m evaluation --split places-check    other templates, streets and towns: scores only
    python -m evaluation --split places-2        other shapes, and its places-2-check
    python -m evaluation --split places-clean    nothing private, much that looks like an address

The first address set (practice.py) has well-formed addresses in short sentences.
Here they are broken over lines, split over fields of JSON, XML, CSV, SQL and
forms, written with and without a house number, and come from many countries.
STREET, CITY, REGION and CODE are parts standing alone; FULL is an address in one piece.
"""

import random
import re
import textwrap
from typing import Dict, List

from .documents import Document
from .practice import _Maker

_STREET_WORDS = {
    "tune": "Street St St. Avenue Ave Ave. Road Rd Drive Dr. Lane Ln Boulevard Blvd. Court Way Place Pl Circle Cir Terrace Trail Parkway Pkwy Highway Crescent Plaza "
            "Ridge Point Loop Pike Crossing Knolls Cove Track Shoals Mews Hollow".split(),
    "check": "Street St Avenue Ave Road Rd. Drive Dr Lane Ln. Boulevard Blvd Ct Ct. Way Place Cir. Ter Trl Parkway Hwy Square Sq Alley Grove Close Row Walk Heights "
             "Meadows Springs Station View Glen Mill Run Bend Path Forge".split(),
}
_NAMES = {
    "tune": ["Maple", "Church", "High", "Washington", "Martin Luther King Jr", "Lake Shore", "Main", "Old Mill", "County Line", "Pine Ridge", "King's", "O'Neill"],
    "check": ["Oak", "Station", "Park", "Jefferson", "St. Mary's", "River Bend", "Second", "Long Meadow", "Industrial Park", "Cedar Hill", "Queen's", "McAllister"],
}
_TOWNS = {
    "tune": ["Springfield", "Omaha", "Baton Rouge", "Salt Lake City", "St. Louis", "Kansas City", "Reading", "Mobile", "Leeds", "Bath", "Toronto", "Cork"],
    "check": ["Greenville", "Tulsa", "Santa Fe", "Colorado Springs", "St. Paul", "Jersey City", "Bend", "Surprise", "Bristol", "Hull", "Ottawa", "Galway"],
}
_STATES = {
    "tune": {"TX": "Texas", "CA": "California", "NC": "North Carolina", "OH": "Ohio", "IN": "Indiana", "WA": "Washington", "NM": "New Mexico", "ME": "Maine"},
    "check": {"FL": "Florida", "NY": "New York", "OR": "Oregon", "SD": "South Dakota", "PA": "Pennsylvania", "MI": "Michigan", "WV": "West Virginia", "GA": "Georgia"},
}
_PEOPLE = {"tune": ["Laura Bennett", "Marcus Hill", "Priya Sharma", "Tom Fisher"], "check": ["Helen Foster", "David Cole", "Anita Desai", "Peter Walsh"]}
_FIRMS = {"tune": ["Harbor Dental Group", "Northfield Supply Co."], "check": ["Lakeside Legal LLP", "Summit Freight Inc."]}


class _Address:
    """One address and its parts. A country decides the order and the shape of the postcode."""

    def __init__(self, half: str, rng: random.Random, country: str):
        self.half, self.r, self.m = half, rng, _Maker(half, rng)
        m, r = self.m, rng
        self.PERSON, self.FIRM = r.choice(_PEOPLE[half]), r.choice(_FIRMS[half])
        self.CITY = r.choice(_TOWNS[half]) if r.random() < 0.4 else m.city()
        short = r.choice(list(_STATES[half]))
        self.REGION = short if r.random() < 0.6 else _STATES[half][short]
        self.CODE, self.COUNTRY = m.zip(), r.choice(["USA", "United States", "US"])
        self.STREET = self.us_street()
        if country == "UK":
            self.STREET = self.uk_street()
            self.CODE = f"{m.letters(r.choice([1, 2]))}{r.randint(1, 20)} {r.randint(1, 9)}{m.letters(2)}"
            self.REGION = r.choice(["Kent", "Surrey", "Devon"] if half == "tune" else ["Essex", "Norfolk", "Cumbria"])
            self.COUNTRY = r.choice(["UK", "United Kingdom", "England"])
        elif country == "world":
            self.STREET, self.CODE, self.COUNTRY = self.world()
            self.CITY, self.REGION = m.word(), ""
        self.country = country

    def street_name(self) -> str:
        r, m = self.r, self.m
        name = r.choice([m.word(), m.word(), r.choice(_NAMES[self.half]), r.choice(_NAMES[self.half]), f"{r.randint(1, 13) * 10 + 4}th"])
        ahead, behind = r.random(), r.random()
        return (f"{r.choice(['N', 'W.', 'East', 'SW'])} " if ahead < 0.2 else "") + f"{name} {r.choice(_STREET_WORDS[self.half])}" + (f" {r.choice(['NW', 'S', 'East'])}" if behind < 0.1 else "")

    def unit(self) -> str:
        r, m = self.r, self.m
        return r.choice({"tune": [f"Apt {r.randint(1, 40)}{m.letters(1)}", f"Suite {m.digits(3)}", f"Unit {r.randint(1, 60)}", f"#{m.digits(3)}", f"Ste. {m.digits(3)}", f"{r.randint(2, 9)}th Floor",
                                  f"Bldg. {m.letters(1)}", f"Room {m.digits(3)}"],
                         "check": [f"Apartment {r.randint(1, 40)}", f"Ste {m.digits(3)}", f"Unit {m.letters(1)}{r.randint(1, 9)}", f"# {m.digits(2)}", f"Apt. {m.letters(1)}", f"Floor {r.randint(2, 30)}",
                                   f"Building {r.randint(1, 12)}", f"Suite {m.letters(1)}-{m.digits(2)}"]}[self.half])

    def us_street(self) -> str:
        r, m, x = self.r, self.m, self.r.random()
        if x < 0.10:
            return r.choice({"tune": ["P.O. Box ", "PO Box "], "check": ["P. O. Box ", "Post Office Box ", "PO BOX "]}[self.half]) + m.digits(r.choice([3, 4, 5]))
        if x < 0.16:
            return r.choice({"tune": [f"{m.number()} County Road {m.digits(3)}", f"One {m.word()} Plaza", f"{m.number()} Highway {r.randint(2, 99)} South"],
                             "check": [f"{m.number()} State Route {r.randint(2, 99)}", f"Two {m.word()} Center", f"{m.number()} US Highway {r.randint(2, 99)}", f"RR {r.randint(1, 9)} Box {m.digits(3)}"]}[self.half])
        street = f"{m.number()} {self.street_name()}"
        if x > 0.88:
            return f"{self.unit()}, {street}"
        return street + (r.choice([" ", ", "]) + self.unit() if x > 0.6 else "")

    def uk_street(self) -> str:
        r, m = self.r, self.m
        road = f"{r.choice([m.word(), r.choice(_NAMES[self.half])])} {r.choice({'tune': ['Road', 'Lane', 'Street', 'Close'], 'check': ['Avenue', 'Way', 'Gardens', 'Hill']}[self.half])}"
        house = r.choice({"tune": [f"{m.word()} House", "Rose Cottage", f"Flat {r.randint(1, 30)}, {m.word()} Court"],
                          "check": [f"{m.word()} Farm", "The Old Rectory", "Ivy Cottage", f"Unit {r.randint(1, 30)}, {m.word()} Business Park"]}[self.half])
        return r.choice([f"{r.randint(1, 250)} {road}", f"{house}, {road}", f"{house}, {r.randint(1, 99)} {road}"])

    def world(self) -> tuple:
        r, m, w, n = self.r, self.m, self.m.word(), str(self.r.randint(1, 240))
        d = m.digits
        return r.choice({
            "tune": [(f"{w}straße {n}", d(5), "Germany"), (f"{n} rue {w}", d(5), "France"), (f"Calle {w} {n}, 3º B", d(5), "Spain"), (f"Via {w} {n}", d(5), "Italy"),
                     (f"{w}laan {n}", f"{d(4)} {m.letters(2)}", "Netherlands"), (f"ul. {w}a {n}/4", f"{d(2)}-{d(3)}", "Poland"), (f"{n} {w} Marg", d(6), "India"),
                     (f"Rua {w}, {n}", f"{d(5)}-{d(3)}", "Brazil"), (f"{n} {w} Parade", "2" + d(3), "Australia")],
            "check": [(f"{w}gasse {n}", d(4), "Austria"), (f"{n}, boulevard de {w}", d(5), "France"), (f"Avenida de {w}, {n}", d(5), "Mexico"), (f"Viale {w} {n}", d(5), "Italy"),
                      (f"{w}vägen {n}", f"{d(3)} {d(2)}", "Sweden"), (f"{w}gade {n}", d(4), "Denmark"), (f"{n} {w} Nagar", d(6), "India"),
                      (f"Travessa {w} {n}", f"{d(4)}-{d(3)}", "Portugal"), (f"{n} {w} Esplanade", "3" + d(3), "Australia")]}[self.half])

    @property
    def tail(self) -> str:
        if self.country == "world":
            return f"{self.CODE} {self.CITY}" if self.COUNTRY not in ("Australia", "India") else f"{self.CITY} {self.CODE}"
        if self.country == "UK":
            return self.r.choice([f"{self.CITY}, {self.CODE}", f"{self.CITY} {self.CODE}", f"{self.CITY}, {self.REGION}, {self.CODE}"])
        return self.r.choice([f"{self.CITY}, {self.REGION} {self.CODE}"] * 3 + [f"{self.CITY} {self.REGION} {self.CODE}", f"{self.CITY}, {self.REGION}, {self.CODE}"])

    @property
    def FULL(self) -> str:
        end = f", {self.COUNTRY}" if self.r.random() < (0.7 if self.country == "world" else 0.15) else ""
        return f"{self.STREET}, {self.tail}{end}"

    @property
    def LINES(self) -> str:
        r, street = self.r, self.STREET
        if ", " in street and r.random() < 0.6:
            street = street.replace(", ", r.choice(["\n", ",\n"]))
        tail = self.tail
        if self.country == "UK":
            tail = tail.replace(", ", "\n")
        return f"{street}{r.choice(['', '', ','])}\n{tail}" + (f"\n{self.COUNTRY}" if self.country == "world" or r.random() < 0.2 else "")


# "~" before a template wraps its text at a narrow width, so that addresses break anywhere
_T: Dict[str, List[str]] = {
    "places": [
        '{{\n  "name": "{PERSON}",\n  "street": "{STREET}",\n  "city": "{CITY}",\n  "state": "{REGION}",\n  "zip": "{CODE}"\n}}',
        '{{"customer": {{"id": 7, "address": {{"line1": "{STREET}", "line2": null, "city": "{CITY}", "postal_code": "{CODE}", "country": "{COUNTRY}"}}}}}}',
        '{{"shippingAddress":{{"streetAddress":"{STREET}","addressLocality":"{CITY}","addressRegion":"{REGION}","postalCode":"{CODE}"}}}}',
        "<customer>\n  <street>{STREET}</street>\n  <city>{CITY}</city>\n  <state>{REGION}</state>\n  <zipCode>{CODE}</zipCode>\n</customer>",
        "id,name,street,city,state,zip\n1,{PERSON},\"{STREET}\",{CITY},{REGION},{CODE}\n2,{PERSON},\"{STREET}\",{CITY},{REGION},{CODE}",
        "order_id;recipient;address;status\n1001;{PERSON};{FULL};shipped",
        "Name\tStreet\tTown\tPostcode\n{PERSON}\t{STREET}\t{CITY}\t{CODE}\n{PERSON}\t{STREET}\t{CITY}\t{CODE}",
        "| Customer | Address | City | Zip |\n|---|---|---|---|\n| {PERSON} | {STREET} | {CITY} | {CODE} |",
        "Street: {STREET}\nCity: {CITY}\nState: {REGION}\nZIP Code: {CODE}\nCountry: {COUNTRY}",
        "Address line 1: {STREET}\nAddress line 2: n/a\nTown/City: {CITY}\nPostcode: {CODE}",
        "home_address={STREET}\nhome_city={CITY}\nhome_state={REGION}\nhome_zip={CODE}\nplan=basic",
        "customer:\n  name: {PERSON}\n  address:\n    street: {STREET}\n    city: {CITY}\n    postcode: {CODE}\n  tier: gold",
        "INSERT INTO customers (name, street, city, state, zip) VALUES ('{PERSON}', '{STREET}', '{CITY}', '{REGION}', '{CODE}');",
        "BEGIN:VCARD\nVERSION:3.0\nFN:{PERSON}\nADR;TYPE=home:;;{STREET};{CITY};{REGION};{CODE};{COUNTRY}\nEND:VCARD",
        "N1*ST*{FIRM}~\nN3*{STREET}~\nN4*{CITY}*{REGION}*{CODE}~\nPER*IC*Desk~",
        "{PERSON}\n{LINES}\n\nMarch 3, 2025\n\nDear Sir or Madam,\n\nPlease find our reply enclosed.",
        "~This Lease Agreement is entered into by and between {PERSON} (the Tenant), residing at {FULL}, and {FIRM} (the Landlord), for the premises described in Schedule A.",
        "~The Company has its principal place of business at {FULL}. Any notice under this Agreement must be sent in writing to that address, with a copy to the Company's legal department.",
        "~WHEREAS the Borrower owns the real property commonly known as {FULL} (the \"Property\"), and wishes to refinance the loan secured by it;",
        "Bill To:\n{FIRM}\nAttn: {PERSON}\n{LINES}\n\nInvoice Date: 04/02/2025\nTerms: Net 30",
        "SHIP FROM                      SHIP TO\nWarehouse 4                    {PERSON}\nDock 12                        {STREET}\n                               {CITY}, {REGION} {CODE}",
        "Thanks,\n{PERSON}\nOperations Manager | {FIRM}\n{FULL}\nwww.example.com",
        "We moved from {CITY} to a small house on {STREET} last spring and love it.",
        "{PERSON} was born in {CITY} and now works for the county.",
        "Agent: what's the postcode?\nCaller: it's {CODE}\nAgent: and the first line of the address?\nCaller: {STREET}",
        "Where are you based? I live in {CITY}, {REGION}. You?",
        "Property address\n{STREET}\n\nCity\n{CITY}\n\nPostal code\n{CODE}",
        "Patient lives alone at {STREET} in {CITY}. Daughter visits daily.",
        "Send cheques to {FULL}. Do not send cash.",
        "Return address: {STREET} {CITY} {REGION} {CODE}",
        "Applicant's current residence ({FULL}) was verified on 4 May.",
        "SHIPMENT NOTICE. DELIVER TO {FULL}. SIGNATURE REQUIRED.",
        "<p>Visit us:<br>{STREET}<br>{CITY}, {REGION} {CODE}</p>",
        "[2025-02-03 10:11:12] INFO geocode ok address=\"{FULL}\" ms=41",
        "Emergency contact: {PERSON}, {STREET}, {CITY}",
        "The accident happened near {STREET}, a few minutes from the school.",
    ],
    "places-check": [
        '{{\n  "patient": "{PERSON}",\n  "address_line_1": "{STREET}",\n  "town": "{CITY}",\n  "province": "{REGION}",\n  "postcode": "{CODE}"\n}}',
        '{{"location": {{"address1": "{STREET}", "address2": "", "cityName": "{CITY}", "stateCode": "{REGION}", "zipcode": "{CODE}"}}, "open": true}}',
        '[{{"employee":"{PERSON}","homeStreet":"{STREET}","homeCity":"{CITY}","homePostalCode":"{CODE}"}}]',
        "<Addr><StrtNm>{STREET}</StrtNm><PstCd>{CODE}</PstCd><TwnNm>{CITY}</TwnNm><Ctry>{COUNTRY}</Ctry></Addr>",
        "customer_name,address,city,postal_code,balance\n{PERSON},\"{STREET}\",{CITY},{CODE},12.50\n{PERSON},\"{STREET}\",{CITY},{CODE},99.10",
        "Driver|Pickup address|Notes\n{PERSON}|{FULL}|ring twice",
        "Employee\tHome address\tCity\tState\tZip code\n{PERSON}\t{STREET}\t{CITY}\t{REGION}\t{CODE}",
        "Mailing Address: {STREET}\nCity/Town: {CITY}\nState/Province: {REGION}\nZip/Postal Code: {CODE}",
        "Residential street address\t{STREET}\nSuburb or town\t{CITY}\nPostcode\t{CODE}",
        "billing.street = \"{STREET}\"\nbilling.city = \"{CITY}\"\nbilling.zip = \"{CODE}\"\nbilling.currency = \"USD\"",
        "contact:\n  - full_name: {PERSON}\n    street_address: \"{STREET}\"\n    locality: \"{CITY}\"\n    postal_code: \"{CODE}\"",
        "INSERT INTO sites (id, address, city, postcode) VALUES (4, '{STREET}', '{CITY}', '{CODE}'), (5, '{STREET}', '{CITY}', '{CODE}');",
        "PID|1||4471||Doe||||||{STREET}^^{CITY}^{REGION}^{CODE}||",
        ":50K:/7781\n{PERSON}\n{LINES}\n:71A:SHA",
        "{FIRM}\n{LINES}\n\nVia certified mail\n\nRe: Notice of default\n\nTo {PERSON}:\n{LINES}",
        "~IN WITNESS WHEREOF, {PERSON}, whose address is {FULL}, has signed this deed in the presence of the witnesses named below on the date first written above.",
        "~{FIRM}, a company with registered office at {FULL} (hereinafter the Supplier), agrees to deliver the goods listed in Annex 1 within thirty days.",
        "~All claims must be mailed to the administrator at {FULL} no later than sixty days after the date of this notice, or they will not be considered.",
        "Remit payment to:\n    {FIRM}\n    {LINES}\n\nAmount due: $410.00",
        "BUYER                 SELLER\n{PERSON}         {FIRM}\n{STREET}, {CITY}, {REGION} {CODE}",
        "Best regards\n--\n{PERSON} · {FIRM} · {FULL}",
        "My sister just bought a flat on {STREET}, it is lovely.",
        "The suspect, who grew up in {CITY}, was seen leaving town.",
        "Bot: Please enter your ZIP or postal code.\nUser: {CODE}\nBot: And your street?\nUser: {STREET}",
        "Hi, I'm {PERSON} from {CITY}, {REGION}, calling about my bill.",
        "Current address\n{STREET}\n{CITY}\n{REGION}\n{CODE}",
        "The claimant resides in {CITY} with two children, at {STREET}.",
        "Our new office opens Monday at {FULL}! Coffee is on us.",
        "Deliver: {STREET}, {CITY} {CODE} - leave with neighbour",
        "Witness statement taken at the home of {PERSON} ({FULL}).",
        "NOTICE OF HEARING. PROPERTY LOCATED AT {FULL}. ALL PERSONS MAY ATTEND.",
        "<td>{PERSON}</td><td>{STREET}</td><td>{CITY}</td><td>{CODE}</td>",
        "WARN parcel 88 undeliverable to='{FULL}' retry=2",
        "Next of kin: {PERSON}, {STREET}, {CITY}, {REGION}",
        "Police were called to {STREET} shortly after nine.",
        "Ship-to address: {STREET} / {CITY} / {REGION} / {CODE}",
    ],
    # A second batch in other shapes, written after the first was solved
    "places-2": [
        '<address street="{STREET}" city="{CITY}" state="{REGION}" zip="{CODE}" verified="true"/>',
        "**Street:** {STREET}\n**City:** {CITY}\n**Postcode:** {CODE}",
        "City: {CITY}, State: {REGION}, ZIP: {CODE}",
        "ts=1718 level=info user=77 city={CITY} zip={CODE} street={STREET} result=ok",
        "customer = {{'address': '{STREET}', 'city': '{CITY}', 'zip_code': {CODE}, 'vip': False}}",
        '{{"address": ["{STREET}", "{CITY}", "{REGION} {CODE}"]}}',
        '{{"formatted": "{STREET}\\n{CITY}, {REGION} {CODE}", "source": "manual"}}',
        "Name            Street                              City               Zip\n{PERSON}   {STREET}   {CITY}   {CODE}",
        "address,phone\n{STREET} {CITY} {REGION} {CODE},on file",
        "<div class=\"adr\"><span class=\"street-address\">{STREET}</span>, <span class=\"locality\">{CITY}</span> <span class=\"postal-code\">{CODE}</span></div>",
        "The premises at {FULL} are leased as they stand.", "Office:\n{FULL}\nOpening hours by appointment.",
        "{PERSON}, of {FULL}, being duly sworn, says:", "From: {PERSON}\nSubject: new address\n\nHi, we moved! It's {STREET}, {CITY} now. Old one still works until May.",
        "Dispatch: unit needed at {STREET}, cross street unknown.", "He gave his address as {STREET}, {CITY}, and signed the form.",
        "- Site 1: {FULL}\n- Site 2: {FULL}", "1. {PERSON}, {FULL}\n2. {PERSON}, {FULL}", "Pick up: {STREET}, {CITY}. Drop off: {STREET}, {CITY}.",
        "Insured location: {FULL}   Year built: 1987   Roof: tile", "Your parcel is on its way to {CITY}. It will reach {CODE} tomorrow.",
        "Home: {STREET}\n      {CITY}, {REGION} {CODE}\nWork: same", "Customer in {CITY} reports no hot water.", "Weather for {CITY}, {REGION}: rain, 12 degrees.",
        "Country: {COUNTRY}\nPost code: {CODE}\nCity: {CITY}\nStreet and number: {STREET}", "The tenant at {STREET} has not paid since March.",
    ],
    "places-2-check": [
        '<location address1="{STREET}" town="{CITY}" postcode="{CODE}" type="depot"/>',
        "* *Address*: {STREET}\n* *City*: {CITY}\n* *Zip code*: {CODE}",
        "Town: {CITY}; Postcode: {CODE}; Address: {STREET}",
        "event=order_created ship_city={CITY} ship_zip={CODE} ship_address={STREET} total=20",
        "row = dict(street='{STREET}', city='{CITY}', postal_code='{CODE}', active=True)",
        '{{"addressLines": ["{STREET}"], "locality": "{CITY}", "postalCode": "{CODE}"}}',
        '{{"mailing": "{STREET}\\n{CITY} {REGION} {CODE}", "id": 9}}',
        "Contact        Address                             Town              Postcode\n{PERSON}   {STREET}   {CITY}   {CODE}",
        "id;home\n17;{STREET}, {CITY}, {REGION} {CODE}",
        "<li itemprop=\"streetAddress\">{STREET}</li><li itemprop=\"addressLocality\">{CITY}</li><li itemprop=\"postalCode\">{CODE}</li>",
        "Title to the land at {FULL} passes on completion.", "Head office\n{FULL}\nOpen weekdays",
        "I, {PERSON}, residing at {FULL}, make this statement freely.", "Hey, can you drop the keys at {STREET}, {CITY}? Thanks a lot!",
        "Smoke reported at {STREET}, caller on scene.", "She listed {STREET}, {CITY}, as her last address.",
        "a) {FULL}\nb) {FULL}", "{PERSON} - {FULL}\n{PERSON} - {FULL}", "Origin: {STREET}, {CITY}\nDestination: {STREET}, {CITY}",
        "Subject property: {FULL}. Lot size 0.25 acre. Zoned residential.", "Your order leaves {CITY} tonight and should arrive in {CODE} on Friday.",
        "Deliver to:   {STREET}\n              {CITY} {REGION} {CODE}\nSignature: ________", "A resident of {CITY} complained about the noise.", "Flights to {CITY}, {REGION} are delayed.",
        "Land: {COUNTRY}\nPLZ: {CODE}\nOrt: {CITY}\nStraße: {STREET}", "The leak at {STREET} was fixed on Tuesday.",
    ],
}
_CLEAN = [
    '{{"state": "active", "code": "{D5}", "region": "eu-west-1", "city": null}}', "Status code: {D3}\nExit code: {D3}\nState: running\nLocation: none",
    "The order holds {D3} Red Oak Boards and {D2} Pine Panels, packed by hand.", "In 2019 Park Rangers counted {D3} birds; in 2020 they saw {D4}.",
    "Step {D2} Open the Main Menu\nStep {D2} Close the Side Panel", "Building {D2} units took 14 weeks, said the team at Point 3.",
    "zip -r archive.zip src/ && unzip -l archive.zip | head -{D2}", "The memory address is 0x{D5}f and the line is {D3}.", "item,colour,size,zip_pocket\n{D4},red,{D2},yes\n{D4},blue,{D2},no",
    "Chapter 4 Long Road Ahead\nPage {D3}\nThe court found for neither side.", "CREATE TABLE places (id INT, street TEXT, city TEXT, zip CHAR(5));", "def format_address(street, city, state, zip_code):\n    return f'{{street}}, {{city}}'",
    "Please enter your street, city, state and zip code in the form below. All {D2} fields are required.", "Room {D3} is free at 10. Bring {D2} Large Folders.",
    "The city council approved {D2} new bus stops. The street will be closed to cars.", "Total: {D4} Units\nQuantity: {D3} Blocks\nPart: {D5}", "Postal code format: five digits, for example 00000.",
    "Address the issue in {D2} days. Address: see attached form.", "City: required\nState: required\nZip: required", "The team won {D2} games on the road and lost {D2} at home, a record since 1998.",
    "error: invalid postcode, line {D3}\nerror: unknown state 'pending', line {D3}", "Take {D2} Vitamin Way tablets? No, ask the pharmacist first.", "SELECT city, COUNT(*) FROM orders WHERE state = 'open' GROUP BY city LIMIT {D2};",
    "Highway repairs begin in spring. About {D4} drivers use the route every day.",
]
PLACES = [*_T, "places-clean"]


def places(split: str, per_template: int = 12) -> List[Document]:
    half = "check" if split.endswith("-check") else "tune"
    docs = []
    for t, template in enumerate(_CLEAN if split == "places-clean" else _T[split]):
        rng = random.Random(f"{split}/{t}")
        wrap = template.startswith("~")
        for i in range(per_template):
            text, spans, at = "", [], 0
            body = template.lstrip("~") if wrap else template
            region = "{REGION}" in body or "*" in body
            pool = ["US"] if region else ["US", "US", "US", "UK", "world"]
            address, used = None, set()
            for m in re.finditer(r"\{\{|\}\}|\{([A-Z_]+)(\d?)\}", body):
                text += body[at:m.start()]
                at = m.end()
                if not m[1]:
                    text += m.group()[0]
                    continue
                if m[1] == "D":
                    text += str(rng.randint(10 ** (int(m[2]) - 1), 10 ** int(m[2]) - 1))
                    continue
                if address is None or m[1] in used:     # a second row is about another address
                    address, used = _Address(half, rng, rng.choice(pool)), set()
                used.add(m[1])
                value = getattr(address, m[1])
                if m[1] in ("STREET", "FULL") and body.startswith(("SHIPMENT", "NOTICE")):
                    value = value.upper()
                if m[1] == "LINES":
                    value = value.replace("\n", "\n" + re.search(r"[ ]*$", text.split("\n")[-1]).group())
                if m[1] not in ("COUNTRY", "FIRM"):
                    spans.append((len(text), len(text) + len(value), "FULL" if m[1] == "LINES" else m[1]))
                text += value
            text += body[at:]
            if wrap:    # a line break takes the place of one space, so the spans still fit
                text = "\n".join(textwrap.wrap(text, rng.choice([38, 46, 58, 72]), break_long_words=False, break_on_hyphens=False))
            docs.append(Document(f"{'check-' * (half == 'check')}{split}-{t}-{i}", text, spans, f"{split}-{t}", ["places"]))
    return docs
